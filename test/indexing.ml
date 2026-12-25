open Bigarray
open Openxla

let vector kind values = genarray_of_array1 (Array1.of_array kind c_layout values)

let reject f =
  match f () with
  | _ -> failwith "Expected invalid indexing operation to fail"
  | exception (Invalid_argument _ | Error _) -> ()

let run client =
  let builder = Builder.create "indexing" in
  let x = Op.parameter builder ~index:0 (Shape.create F32 [|2; 3; 4|]) in
  let indices = Op.parameter builder ~index:1 (Shape.create S32 [|4|]) in
  let columns = Op.constant builder (vector int64 [|3L; 1L|]) in
  let none = Op.constant builder (vector int32 [||]) in
  let starts = [|0; 1; 0|] and limits = [|2; 3; 4|] in
  let block = Op.slice x ~starts ~limits in
  let strided = Op.slice x ~starts ~limits ~strides:[|1; 2; 3|] in
  let empty = Op.slice x ~starts ~limits:[|2; 1; 4|] in
  let rows = Op.index_select x ~axis:(-2) ~indices in
  let cols = Op.index_select x ~axis:2 ~indices:columns in
  let no_rows = Op.index_select empty ~axis:1 ~indices:none in
  let no_batches = Op.index_select x ~axis:0 ~indices:none in
  reject (fun () -> Op.slice x ~starts:[|0|] ~limits);
  reject (fun () -> Op.slice x ~starts ~limits:[|2; 3|]);
  reject (fun () -> Op.slice x ~starts ~limits ~strides:[|1|]);
  reject (fun () -> Op.slice x ~starts ~limits ~strides:[|1; 0; 1|]);
  reject (fun () -> Op.slice x ~starts:[|0; -1; 0|] ~limits);
  reject (fun () -> Op.slice x ~starts ~limits:[|2; 0; 4|]);
  reject (fun () -> Op.slice x ~starts ~limits:[|2; 3; 5|]);
  reject (fun () -> Op.index_select x ~axis:3 ~indices);
  reject (fun () -> Op.index_select x ~axis:(-4) ~indices);
  reject (fun () -> Op.index_select empty ~axis:1 ~indices);
  reject (fun () -> Op.index_select x ~axis:0 ~indices:(Op.scalar_s32 builder 0l));
  reject (fun () -> Op.index_select x ~axis:0 ~indices:(Op.convert indices F32));
  let other = Op.constant (Builder.create "other") (vector int32 [|1l|]) in
  reject (fun () -> Op.index_select x ~axis:0 ~indices:other);
  let program = Computation.tuple [|block; strided; rows; cols; no_rows; no_batches|] in
  let data = Array3.init float32 c_layout 2 3 4
    (fun i j k -> float_of_int (100 * i + 10 * j + k)) in
  let results = Executable.run (Executable.compile client program)
    [|Buffer.of_bigarray client (genarray_of_array3 data);
      Buffer.of_bigarray client (vector int32 [|1l; -1l; 1l; 99l|])|] in
  let check index a b c expected =
    assert (Shape.dims (Buffer.shape results.(index)) = [|a; b; c|]);
    let values = array3_of_genarray (Buffer.to_bigarray results.(index) ~kind:float32) in
    for i = 0 to a - 1 do
      for j = 0 to b - 1 do
        for k = 0 to c - 1 do assert (values.{i,j,k} = expected i j k) done
      done
    done
  in
  check 0 2 2 4 (fun i j k -> data.{i,j + 1,k});
  check 1 2 1 2 (fun i _ k -> data.{i,1,3 * k});
  check 2 2 4 4 (fun i j k -> data.{i,[|1; 0; 1; 2|].(j),k});
  check 3 2 3 2 (fun i j k -> data.{i,j,[|3; 1|].(k)});
  assert (Shape.dims (Buffer.shape results.(4)) = [|2; 0; 4|]);
  assert (Shape.dims (Buffer.shape results.(5)) = [|0; 3; 4|])
