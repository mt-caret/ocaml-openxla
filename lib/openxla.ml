open Bigarray

exception Error of string
let () = Callback.register_exception "ocaml_openxla.error" (Error "")

module Raw = struct
  type client
  type buffer
  type builder
  type op
  type computation
  type executable
  external load : string -> unit = "caml_ox_load"
  external client : unit -> client = "caml_ox_client"
  external device_count : client -> int = "caml_ox_device_count"
  external buffer : client -> ('a, 'b, c_layout) Genarray.t -> buffer = "caml_ox_buffer"
  external buffer_shape : buffer -> int * int array = "caml_ox_buffer_shape"
  external buffer_copy : buffer -> ('a, 'b, c_layout) Genarray.t -> unit = "caml_ox_buffer_copy"
  external builder : string -> builder = "caml_ox_builder"
  external parameter : builder -> int -> int array -> int -> string -> op = "caml_ox_parameter"
  external constant : builder -> ('a, 'b, c_layout) Genarray.t -> op = "caml_ox_constant"
  external binary : int -> op -> op -> op = "caml_ox_binary"
  external unary : int -> op -> op = "caml_ox_unary"
  external reshape : op -> int array -> op = "caml_ox_reshape"
  external transpose : op -> int array -> op = "caml_ox_transpose"
  external broadcast : op -> int array -> int array -> op = "caml_ox_broadcast"
  external reduce_sum : op -> int array -> op = "caml_ox_reduce_sum"
  external convert : op -> int -> op = "caml_ox_convert"
  external op_shape : op -> int * int array = "caml_ox_op_shape"
  external computation : op array -> bool -> computation = "caml_ox_computation"
  external compile : client -> computation -> executable = "caml_ox_compile"
  external execute : executable -> buffer array -> buffer array = "caml_ox_execute"
end

module Backend = struct let load = Raw.load end

module Element_type = struct
  type t = F32 | F64 | S32 | S64
  let of_kind : type a b. (a, b) kind -> t = function
    | Float32 -> F32 | Float64 -> F64 | Int32 -> S32 | Int64 -> S64
    | _ -> invalid_arg "Openxla: supported Bigarray kinds are float32, float64, int32 and int64"
  let to_string = function F32 -> "f32" | F64 -> "f64" | S32 -> "s32" | S64 -> "s64"
  let to_int = function F32 -> 0 | F64 -> 1 | S32 -> 2 | S64 -> 3
  let of_int = function
    | 0 -> F32 | 1 -> F64 | 2 -> S32 | 3 -> S64
    | _ -> raise (Error "Unsupported element type returned by backend")
end

let check_dims dims =
  if Array.length dims > 16 then invalid_arg "Openxla: maximum rank is 16";
  Array.iter (fun n -> if n < 0 then invalid_arg "Openxla: negative dimension") dims;
  if Array.exists ((=) 0) dims then 0
  else Array.fold_left (fun size n ->
    if n <> 0 && size > max_int / n then invalid_arg "Openxla: tensor dimensions overflow";
    size * n) 1 dims

module Shape = struct
  type t = { element_type : Element_type.t; dims : int array }
  let create element_type dims =
    let elements = check_dims dims in
    let bytes = match element_type with Element_type.F32 | S32 -> 4 | F64 | S64 -> 8 in
    if elements > max_int / bytes then invalid_arg "Openxla: tensor byte size overflows";
    { element_type; dims = Array.copy dims }
  let element_type t = t.element_type
  let dims t = Array.copy t.dims
  let rank t = Array.length t.dims
  let num_elements t = check_dims t.dims
  let to_string t =
    Printf.sprintf "%s[%s]" (Element_type.to_string t.element_type)
      (String.concat "," (Array.to_list (Array.map string_of_int t.dims)))
  let of_raw (dtype, dims) = create (Element_type.of_int dtype) dims
end

module Client = struct
  type t = Raw.client
  let cpu = Raw.client
  let device_count = Raw.device_count
end

module Buffer = struct
  type t = Raw.buffer
  let of_bigarray client array =
    ignore (Element_type.of_kind (Genarray.kind array));
    Raw.buffer client array
  let shape t = Shape.of_raw (Raw.buffer_shape t)
  let to_bigarray t ~kind =
    let s = shape t in
    if Element_type.of_kind kind <> Shape.element_type s then
      invalid_arg "Openxla.Buffer.to_bigarray: kind does not match buffer element type";
    let array = Genarray.create kind c_layout (Shape.dims s) in
    Raw.buffer_copy t array;
    array
end

module Builder = struct
  type t = Raw.builder
  let create name =
    if String.contains name '\000' then invalid_arg "Openxla: builder name contains NUL";
    Raw.builder name
end

module Op = struct
  type t = Raw.op
  let parameter builder ~index ?(name = "") shape =
    if index < 0 then invalid_arg "Openxla: negative parameter index";
    if String.contains name '\000' then invalid_arg "Openxla: parameter name contains NUL";
    Raw.parameter builder (Element_type.to_int (Shape.element_type shape)) (Shape.dims shape) index name
  let constant builder array =
    ignore (Element_type.of_kind (Genarray.kind array));
    Raw.constant builder array
  let scalar kind builder value =
    let array = Genarray.create kind c_layout [||] in
    Genarray.set array [||] value;
    constant builder array
  let scalar_f32 = scalar float32
  let scalar_f64 = scalar float64
  let scalar_s32 = scalar int32
  let scalar_s64 = scalar int64
  let shape op = Shape.of_raw (Raw.op_shape op)
  let add = Raw.binary 0
  let sub = Raw.binary 1
  let mul = Raw.binary 2
  let div = Raw.binary 3
  let min = Raw.binary 4
  let max = Raw.binary 5
  let dot = Raw.binary 6
  let neg = Raw.unary 0
  let exp = Raw.unary 1
  let log = Raw.unary 2
  let tanh = Raw.unary 3
  let sqrt = Raw.unary 4
  let abs = Raw.unary 5
  let reshape op dims =
    ignore (Shape.create (Shape.element_type (shape op)) dims);
    Raw.reshape op dims
  let check_axes ~rank axes =
    if Array.length axes > rank then invalid_arg "Openxla: too many axes";
    let seen = Array.make rank false in
    Array.iter (fun axis ->
      if axis < 0 || axis >= rank then invalid_arg "Openxla: axis out of range";
      if seen.(axis) then invalid_arg "Openxla: duplicate axis";
      seen.(axis) <- true) axes
  let transpose op axes =
    let rank = Shape.rank (shape op) in
    if Array.length axes <> rank then invalid_arg "Openxla: transpose needs one entry per axis";
    check_axes ~rank axes;
    Raw.transpose op axes
  let broadcast_in_dim op ~dims ~axes =
    let input_shape = shape op in
    ignore (Shape.create (Shape.element_type input_shape) dims);
    if Array.length axes <> Shape.rank input_shape then
      invalid_arg "Openxla: broadcast needs one output axis per input axis";
    check_axes ~rank:(Array.length dims) axes;
    Array.iteri (fun i axis ->
      if i > 0 && axes.(i - 1) >= axis then invalid_arg "Openxla: broadcast axes must be increasing") axes;
    Raw.broadcast op dims axes
  let reduce_sum op ~axes =
    check_axes ~rank:(Shape.rank (shape op)) axes;
    Raw.reduce_sum op axes
  let convert op dtype = Raw.convert op (Element_type.to_int dtype)
end

module Computation = struct
  type t = Raw.computation
  let build root = Raw.computation [|root|] false
  let tuple roots =
    if Array.length roots = 0 then invalid_arg "Openxla: empty output tuple";
    Raw.computation roots true
end

module Executable = struct
  type t = Raw.executable
  let compile = Raw.compile
  let run = Raw.execute
end
