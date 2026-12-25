open! Base
open Stdlib.Bigarray
open Openxla

let run client =
  let builder = Builder.create "batched_matmul" in
  let param index dims = Op.parameter builder ~index (Shape.create F32 dims) in
  let left = param 0 [| 2; 2; 3 |]
  and right = param 1 [| 2; 3; 2 |] in
  let v = param 2 [| 3 |] in
  let paired = Op.matmul left right in
  (* [2;1] and [2] broadcast to [2;2], giving all four pairs of matrices. *)
  let pairs = Op.matmul (Op.reshape left [| 2; 1; 2; 3 |]) right in
  let outputs =
    Computation.tuple
      [| paired
       ; pairs
       ; Op.matmul left v
       ; Op.matmul v right
       ; Op.matmul left (Op.reshape v [| 3; 1 |])
       ; Op.matmul v v
      |]
  in
  let input dims values =
    Array1.of_array float32 c_layout values
    |> genarray_of_array1
    |> fun data -> Buffer.of_bigarray client (reshape data dims)
  in
  let results =
    Executable.run
      (Executable.compile client outputs)
      [| input [| 2; 2; 3 |] [| 1.; 2.; 3.; 4.; 5.; 6.; 2.; 0.; 1.; -1.; 1.; 0. |]
       ; input [| 2; 3; 2 |] [| 1.; 0.; 0.; 1.; 1.; -1.; 2.; 1.; 0.; -1.; 1.; 2. |]
       ; input [| 3 |] [| 1.; -1.; 2. |]
      |]
  in
  let check i dims expected =
    let actual = Buffer.to_bigarray results.(i) ~kind:float32 in
    [%test_eq: int array] (Genarray.dims actual) dims;
    let flat = reshape_1 actual (Array.length expected) in
    Array.iteri expected ~f:(fun j x -> assert (Float.(flat.{j} = x)))
  in
  check 0 [| 2; 2; 2 |] [| 4.; -1.; 10.; -1.; 5.; 4.; -2.; -2. |];
  check
    1
    [| 2; 2; 2; 2 |]
    [| 4.; -1.; 10.; -1.; 5.; 5.; 14.; 11.; 3.; -1.; -1.; 1.; 5.; 4.; -2.; -2. |];
  check 2 [| 2; 2 |] [| 5.; 11.; 4.; -2. |];
  check 3 [| 2; 2 |] [| 3.; -3.; 4.; 6. |];
  check 4 [| 2; 2; 1 |] [| 5.; 11.; 4.; -2. |];
  check 5 [||] [| 6. |];
  let shape a b =
    let builder = Builder.create "matmul_shape" in
    let x = Op.parameter builder ~index:0 (Shape.create F32 a) in
    let y = Op.parameter builder ~index:1 (Shape.create F32 b) in
    Op.matmul x y |> Op.shape |> Shape.dims
  in
  [%test_eq: int array] (shape [| 0; 2; 3 |] [| 1; 3; 4 |]) [| 0; 2; 4 |];
  let invalid a b =
    match shape a b with
    | exception Invalid_argument _ -> ()
    | _ -> failwith "matmul accepted incompatible dimensions"
  in
  invalid [||] [| 2; 3; 4 |];
  invalid [| 2; 2; 3 |] [| 4; 3; 2 |];
  invalid [| 2; 2; 3 |] [| 2; 1; 2 |]
;;
