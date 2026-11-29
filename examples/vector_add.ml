open Bigarray
open Openxla

let () =
  let client = Client.cpu () in
  let builder = Builder.create "vector_add" in
  let shape = Shape.create Element_type.F32 [|3|] in
  let x = Op.parameter builder ~index:0 shape in
  let y = Op.parameter builder ~index:1 shape in
  let executable = Executable.compile client (Computation.build (Op.add x y)) in
  let buffer values =
    Buffer.of_bigarray client
      (genarray_of_array1 (Array1.of_array float32 c_layout values))
  in
  let results = Executable.run executable [|buffer [|1.; 2.; 3.|]; buffer [|4.; 5.; 6.|]|] in
  let result = array1_of_genarray (Buffer.to_bigarray results.(0) ~kind:float32) in
  Printf.printf "[%g; %g; %g]\n" result.{0} result.{1} result.{2}
