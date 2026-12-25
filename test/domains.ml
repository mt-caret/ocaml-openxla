open Bigarray
open Openxla

let input client x =
  Array1.of_array float32 c_layout [|x; -.x|]
  |> genarray_of_array1
  |> Buffer.of_bigarray client

let check buffer x =
  let actual = array1_of_genarray (Buffer.to_bigarray buffer ~kind:float32) in
  assert (Array1.dim actual = 2);
  assert (actual.{0} = x && actual.{1} = -.x)

let run client =
  let builder = Builder.create "shared_executable" in
  let param index = Op.parameter builder ~index (Shape.create F32 [|2|]) in
  let computation = Computation.build (Op.add (param 0) (param 1)) in
  let executable = Executable.compile client computation in
  let shared = input client 3. in
  (* Race both the last owner and a separate handle to shared storage. *)
  let handles = List.init 16 (fun i ->
    if i mod 8 < 4 then input client 3. else Buffer.retain shared) in
  let exercise side =
    assert (String.length (Computation.to_hlo_text computation) > 0);
    List.iteri (fun i handle ->
      let x = float_of_int (i + 32 * side) in
      let arg = input client x in
      let add b = (Executable.run executable [|b; arg|]).(0) in
      check (add shared) (3. +. x);
      (* One domain releases this handle while the other borrows it. Either
         the borrow succeeds and stays valid, or release wins the race. *)
      if i mod 2 = side then (
        try
          if i mod 4 < 2 then check handle 3.
          else check (add handle) (3. +. x)
        with Error message when String.ends_with ~suffix:"released" message -> ());
      Buffer.release handle
    ) handles
  in
  (* This standalone test needs exactly one other domain. *)
  let worker = (Domain.Safe.spawn [@alert "-do_not_spawn_domains"]) (fun () -> exercise 1) in
  Fun.protect (fun () -> exercise 0) ~finally:(fun () -> Domain.join worker);
  check shared 3.
