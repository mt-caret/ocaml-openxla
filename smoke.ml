external run : string -> float array = "caml_openxla_probe"

let () =
  if Array.length Sys.argv <> 2 then (
    prerr_endline "Usage: openxla-build-probe /absolute/path/to/libocaml_xla_probe.so";
    exit 2);
  let path = Sys.argv.(1) in
  let path =
    if Filename.is_relative path then Filename.concat (Sys.getcwd ()) path else path
  in
  let result = run path in
  if result <> [| 5.; 7.; 9. |] then failwith "XLA returned an incorrect result";
  Printf.printf "OpenXLA CPU: [1; 2; 3] + [4; 5; 6] = [%g; %g; %g]\n"
    result.(0) result.(1) result.(2)
