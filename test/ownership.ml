open Bigarray
open Openxla

let host () = genarray_of_array1 (Array1.of_array float32 c_layout [|1.; 2.; 3.|])

let check (b @ local) =
  let a = array1_of_genarray (Buffer.to_bigarray b ~kind:float32) in
  assert (a.{0} = 1. && a.{1} = 2. && a.{2} = 3.)

let released f =
  match f () with
  | exception Error message when String.ends_with ~suffix:"released" message -> ()
  | _ -> failwith "Expected use of a released handle to fail"

let program client =
  let b = Builder.create "owned_results" in
  let x = Op.parameter b ~index:0 (Shape.create_iarray F32 [:3:]) in
  Executable.compile client (Computation.tuple [|x; Op.neg x|])

let[@inline never] orphaned_owner b =
  let ignored = Buffer.retain b in
  assert (Buffer.reference_count ignored = 2)

let run client =
  let e = program client in
  let b = Buffer.of_bigarray client (host ()) in
  let alias = b and retained = Buffer.retain b in
  assert (Buffer.reference_count b = 2);
  Buffer.release alias;
  Buffer.release b;
  assert (Buffer.reference_count b = 0);
  assert (Buffer.reference_count retained = 1);
  released (fun () -> Buffer.shape alias);
  released (fun () -> Buffer.retain b);
  released (fun () -> check b);
  released (fun () -> Executable.run e [|b|]);
  check retained;
  orphaned_owner retained;
  Gc.compact ();
  assert (Buffer.reference_count retained = 1);

  (* A reference held by the caller makes scope cleanup observable without GC. *)
  Buffer.with_scope (fun outer ->
    let a = Buffer.retain_in outer retained in
    assert (Buffer.reference_count retained = 2);
    (match Buffer.with_scope (fun inner ->
       let temp = Buffer.retain_in inner a in
       assert (Buffer.reference_count temp = 3);
       check temp;
       raise Exit)
     with
     | exception Exit -> ()
     | _ -> failwith "Scope swallowed a callback exception");
    assert (Buffer.reference_count retained = 2);
    check a [@nontail]);
  assert (Buffer.reference_count retained = 1);

  let escaped = Buffer.with_scope (fun scope ->
    let x = Buffer.of_bigarray_in scope client (host ()) in
    let ys = Executable.run_in scope e (stack_ [:x:]) in
    Buffer.release x;
    let first = Iarray.get ys 0 in
    let second = Iarray.get ys 1 in
    let a = array1_of_genarray (Buffer.to_bigarray second ~kind:float32) in
    assert (a.{1} = -2.);
    check first;
    Buffer.retain first [@nontail])
  in
  assert (Buffer.reference_count escaped = 1);
  Gc.compact ();
  check escaped;
  let outputs = Executable.run_iarray e (stack_ [:escaped:]) in
  check outputs.(0);
  Array.iter Buffer.release outputs;
  Buffer.release escaped;
  Buffer.release retained;
  let bits = genarray_of_array1 (Array1.of_array int16_unsigned c_layout [|0x3f80|]) in
  Buffer.with_scope (fun scope ->
    let b = Buffer.of_bf16_bits_in scope client bits in
    assert ((array1_of_genarray (Buffer.to_bf16_bits b)).{0} = 0x3f80))

let device_memory client =
  (* Fence the upload with a read. Check allocator usage while holding a
     strong reference to the released OCaml handle, without forcing a GC. *)
  let bytes () = Option.get (Client.bytes_in_use client) in
  match Client.bytes_in_use client with
  | None -> print_endline "PJRT allocator statistics unavailable"
  | Some _ ->
    let size = 4 * 1024 * 1024 in
    let host = Genarray.create float32 c_layout [|size|] in
    Genarray.fill host 1.;
    Gc.full_major ();
    let before = bytes () in
    let b = Buffer.of_bigarray client host in
    ignore (Buffer.to_bigarray b ~kind:float32);
    let live = bytes () in
    let hold = Buffer.retain b in
    Buffer.release b;
    let retained = bytes () in
    Buffer.release hold;
    let after = bytes () in
    Printf.printf "PJRT bytes before=%Ld live=%Ld retained=%Ld released=%Ld\n%!"
      before live retained after;
    assert (Buffer.reference_count hold = 0);
    let expected = Int64.of_int (size * 4) in
    assert (Int64.sub live before >= expected);
    assert (Int64.sub retained after >= expected);
    for i = 1 to 8 do
      (match Buffer.with_scope (fun scope ->
         let input = Buffer.of_bigarray_in scope client host in
         ignore (Buffer.to_bigarray input ~kind:float32);
         assert (Int64.sub (bytes ()) after >= expected);
         if i mod 2 = 0 then raise Exit)
       with
       | () -> assert (i mod 2 = 1)
       | exception Exit -> assert (i mod 2 = 0));
      assert (bytes () = after)
    done
