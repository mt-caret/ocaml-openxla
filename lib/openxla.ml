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
  let slice ?strides op ~starts ~limits =
    let dims = Shape.dims (shape op) in
    let rank = Array.length dims in
    let strides = match strides with Some s -> s | None -> Array.make rank 1 in
    if Array.length starts <> rank || Array.length limits <> rank || Array.length strides <> rank then
      invalid_arg "Openxla.Op.slice: expected one start, limit and stride per axis";
    Array.iteri (fun i size ->
      if starts.(i) < 0 || starts.(i) > limits.(i) || limits.(i) > size then
        invalid_arg "Openxla.Op.slice: expected 0 <= start <= limit <= dimension size";
      if strides.(i) <= 0 then invalid_arg "Openxla.Op.slice: strides must be positive") dims;
    Raw.slice op starts limits strides
  let index_select op ~axis ~indices =
    let input = shape op and index_shape = shape indices in
    let rank = Shape.rank input in
    let axis = if axis < 0 then axis + rank else axis in
    if axis < 0 || axis >= rank then invalid_arg "Openxla.Op.index_select: axis out of range";
    (match Shape.rank index_shape, Shape.element_type index_shape with
     | 1, (S32 | S64) -> ()
     | _ -> invalid_arg "Openxla.Op.index_select: expected a vector of S32 or S64 indices");
    let dims = Shape.dims input and count = Shape.num_elements index_shape in
    if dims.(axis) = 0 && count > 0 then
      invalid_arg "Openxla.Op.index_select: cannot select from an empty axis";
    dims.(axis) <- count;
    ignore (Shape.create (Shape.element_type input) dims);
    Raw.gather op axis indices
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
  let convert op dtype = Raw.convert op (Element_type.to_int dtype)

  let with_float_accumulator dtype op f =
    match (dtype : Element_type.t) with
    | F16 | BF16 -> convert (f (convert op F32)) dtype
    | F32 | F64 -> f op
    | _ -> invalid_arg "Openxla: expected floating-point input"

  type reduction = Sum | Prod | Min | Max | All | Any | Mean
  let reduce operation ?(keep_dims = false) op ~axes =
    let input = shape op in
    let dtype = Shape.element_type input in
    let rank = Shape.rank input in
    let axes = Array.map (fun axis -> if axis < 0 then rank + axis else axis) axes in
    check_axes ~rank axes;
    let apply code x = if axes = [||] then x else Raw.reduce code x axes in
    let result = match operation with
      | (All | Any) when dtype <> Pred ->
        invalid_arg "Openxla: logical reduction requires predicate input"
      | (Sum | Prod | Min | Max) when dtype = Pred ->
        invalid_arg "Openxla: convert predicate input to a numeric type"
      | Sum -> apply 0 op
      | Prod -> apply 1 op
      | Min -> apply 2 op
      | Max -> apply 3 op
      | All -> apply 4 op
      | Any -> apply 5 op
      | Mean -> with_float_accumulator dtype op (apply 6)
    in
    if not keep_dims then result else
      let dims = Shape.dims input in
      Array.iter (fun axis -> dims.(axis) <- 1) axes;
      reshape result dims
  let reduce_sum = reduce Sum
  let reduce_prod = reduce Prod
  let reduce_min = reduce Min
  let reduce_max = reduce Max
  let reduce_all = reduce All
  let reduce_any = reduce Any
  let reduce_mean = reduce Mean

  let normalize ~logarithmic ?(axis = -1) op =
    let input = shape op in
    let dims = Shape.dims input and axes = Array.init (Shape.rank input) Fun.id in
    let expand x = broadcast_in_dim x ~dims ~axes in
    with_float_accumulator (Shape.element_type input) op (fun x ->
      let shifted = sub x (expand (reduce_max ~keep_dims:true x ~axes:[|axis|])) in
      let weights = exp shifted in
      let total = reduce_sum ~keep_dims:true weights ~axes:[|axis|] in
      if logarithmic then sub shifted (expand (log total))
      else div weights (expand total))
  let softmax = normalize ~logarithmic:false
  let log_softmax = normalize ~logarithmic:true

  let matmul lhs rhs =
    let left = Shape.dims (shape lhs) and right = Shape.dims (shape rhs) in
    let l = Array.length left and r = Array.length right in
    if l = 0 || r = 0 then invalid_arg "Openxla.Op.matmul: scalar operand";
    let rank = Stdlib.max l r in
    if rank <= 2 then dot lhs rhs else (
      let m = if l = 1 then 1 else left.(l - 2) in
      let k = left.(l - 1) in
      let n = if r = 1 then 1 else right.(r - 1) in
      if k <> right.(if r = 1 then 0 else r - 2) then
        invalid_arg "Openxla.Op.matmul: contracting dimensions differ";
      (* Align batch axes from the right. A missing axis behaves like size 1. *)
      let batch_dim dims i =
        let j = i + Array.length dims - rank in
        if j < 0 then 1 else dims.(j)
      in
      let batch = Array.init (rank - 2) (fun i ->
        match batch_dim left i, batch_dim right i with
        | 1, d | d, 1 -> d
        | a, b when a = b -> a
        | _ -> invalid_arg "Openxla.Op.matmul: incompatible batch dimensions") in
      let expand op input rows cols ~vector_axis =
        let dims = Array.append batch [|rows; cols|] in
        if dims = input then op else
          let len = Array.length input in
          let axes = if len = 1 then [|vector_axis|]
            else Array.init len (fun i -> rank - len + i) in
          broadcast_in_dim op ~dims ~axes
      in
      (* Broadcast vectors directly as a row on the left or a column on the
         right. Only the synthetic matrix dimension is removed afterwards. *)
      let a = expand lhs left m k ~vector_axis:(rank - 1) in
      let b = expand rhs right k n ~vector_axis:(rank - 2) in
      let result = Raw.binary 17 a b in
      if l = 1 then reshape result (Array.append batch [|n|])
      else if r = 1 then reshape result (Array.append batch [|m|])
      else result)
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
