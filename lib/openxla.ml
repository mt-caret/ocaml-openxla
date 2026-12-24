open Bigarray

exception Error of string
let () = Callback.register_exception "ocaml_openxla.error" (Error "")

module Backend = struct let load = Raw.load end

module Element_type = struct
  type t = F32 | F64 | S32 | S64 | Pred | S8 | U8 | S16 | U16 | F16 | BF16
  let to_string = function
    | F32 -> "f32" | F64 -> "f64" | S32 -> "s32" | S64 -> "s64"
    | Pred -> "pred" | S8 -> "s8" | U8 -> "u8" | S16 -> "s16" | U16 -> "u16"
    | F16 -> "f16" | BF16 -> "bf16"
  let width = function
    | Pred | S8 | U8 -> 1
    | S16 | U16 | F16 | BF16 -> 2
    | F32 | S32 -> 4
    | F64 | S64 -> 8
  let to_int = function
    | F32 -> 0 | F64 -> 1 | S32 -> 2 | S64 -> 3 | Pred -> 4
    | S8 -> 5 | U8 -> 6 | S16 -> 7 | U16 -> 8 | F16 -> 9 | BF16 -> 10
  let of_int = function
    | 0 -> F32 | 1 -> F64 | 2 -> S32 | 3 -> S64 | 4 -> Pred
    | 5 -> S8 | 6 -> U8 | 7 -> S16 | 8 -> U16 | 9 -> F16 | 10 -> BF16
    | _ -> raise (Error "Unsupported element type returned by backend")
  let of_kind kind = of_int (Raw.element_type kind)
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
    let bytes = Element_type.width element_type in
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
  let gpu ?plugin ?(device = 0) ?(memory_fraction = 0.75) ?(preallocate = false) () =
    let path = match plugin with
      | Some "" -> invalid_arg "Openxla: empty GPU plugin path"
      | Some path -> path
      | None -> Option.value (Sys.getenv_opt "OPENXLA_GPU_PLUGIN") ~default:""
    in
    if not (memory_fraction > 0. && memory_fraction <= 1.) then
      invalid_arg "Openxla: GPU memory fraction must be in (0, 1]";
    Raw.gpu path device memory_fraction preallocate
  let platform_name client = fst (Raw.client_info client)
  let device_kind client = snd (Raw.client_info client)
  let device_count = Raw.device_count
end

module Buffer = struct
  type t = Raw.buffer
  let of_bigarray client array = Raw.buffer client array false
  let of_bf16_bits client array = Raw.buffer client array true
  let shape t = Shape.of_raw (Raw.buffer_shape t)
  let copy t kind ~bf16_bits =
    let s = shape t in
    let expected = if bf16_bits then Element_type.BF16 else Element_type.of_kind kind in
    if expected <> Shape.element_type s then
      invalid_arg "Openxla.Buffer.to_bigarray: kind does not match buffer element type";
    let array = Genarray.create kind c_layout (Shape.dims s) in
    Raw.buffer_copy t array bf16_bits;
    array
  let to_bigarray t ~kind = copy t kind ~bf16_bits:false
  let to_bf16_bits t = copy t int16_unsigned ~bf16_bits:true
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
  let constant builder array = Raw.constant builder array false
  let constant_bf16_bits builder array = Raw.constant builder array true
  let scalar kind builder value =
    let array = Genarray.create kind c_layout [||] in
    Genarray.set array [||] value;
    constant builder array
  let scalar_f32 = scalar float32
  let scalar_f64 = scalar float64
  let scalar_s32 = scalar int32
  let scalar_s64 = scalar int64
  let scalar_pred builder flag = scalar char builder (if flag then '\001' else '\000')
  let shape op = Shape.of_raw (Raw.op_shape op)
  let add = Raw.binary 0
  let sub = Raw.binary 1
  let mul = Raw.binary 2
  let div = Raw.binary 3
  let min = Raw.binary 4
  let max = Raw.binary 5
  let dot = Raw.binary 6
  let matmul = dot
  let eq = Raw.binary 7
  let ne = Raw.binary 8
  let lt = Raw.binary 9
  let le = Raw.binary 10
  let gt = Raw.binary 11
  let ge = Raw.binary 12
  let bit_and = Raw.binary 13
  let bit_or = Raw.binary 14
  let bit_xor = Raw.binary 15
  let pow = Raw.binary 16
  let select ~mask ~on_true ~on_false = Raw.select mask on_true on_false
  let neg = Raw.unary 0
  let exp = Raw.unary 1
  let log = Raw.unary 2
  let tanh = Raw.unary 3
  let sqrt = Raw.unary 4
  let abs = Raw.unary 5
  let sin = Raw.unary 6
  let cos = Raw.unary 7
  let bit_not = Raw.unary 8
  let expm1 = Raw.unary 9
  let log1p = Raw.unary 10
  let rsqrt = Raw.unary 11
  let erf = Raw.unary 12
  let zeros_like = Raw.unary 13
  let ones_like = Raw.unary 14
  let sigmoid x =
    (match Shape.element_type (shape x) with
     | F16 | BF16 | F32 | F64 -> ()
     | _ -> invalid_arg "Openxla.Op.sigmoid: expected floating-point input");
    let one = ones_like x in
    let z = exp (neg (abs x)) in
    select ~mask:(ge x (zeros_like x)) ~on_true:one ~on_false:z
    |> fun numerator -> div numerator (add one z)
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
  let reduce_sum ?(keep_dims = false) op ~axes =
    let input = shape op in
    if Shape.element_type input = Pred then
      invalid_arg "Openxla.Op.reduce_sum: convert predicate input to a numeric type";
    let rank = Shape.rank input in
    let axes = Array.map (fun axis -> if axis < 0 then rank + axis else axis) axes in
    check_axes ~rank axes;
    let result = Raw.reduce_sum op axes in
    if not keep_dims then result else
      let dims = Shape.dims input in
      Array.iter (fun axis -> dims.(axis) <- 1) axes;
      reshape result dims
  let convert op dtype = Raw.convert op (Element_type.to_int dtype)
end

module Computation = struct
  type t = Raw.computation
  let to_hlo_text = Raw.hlo_text
  let build root = Raw.computation [|root|] false
  let tuple roots =
    if Array.length roots = 0 then invalid_arg "Openxla: empty output tuple";
    Raw.computation roots true
end

module Executable = struct
  type t = Raw.executable
  let compile = Raw.compile
  (* Keep each handle rooted even if the caller mutates its argument array
     while execution releases the runtime lock. *)
  let run executable arguments = Raw.execute executable (Array.copy arguments)
end
