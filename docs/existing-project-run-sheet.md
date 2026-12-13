# MKII OS 1.40C check for a filled copy

Michael runs this on a spare test card. Keep results and files private.
Record the date, actual firmware, selections and PASS or FAIL for each step.
The Modwerk 0.8.5 Blank01 reference is separate from the stock 1.40C check.

1. Follow the [copy and comparison steps](existing-project.md). Include
   a known populated control bank and an unpicked pattern in a target bank.
   Stop on unexpected differences. Note the control sounds and tempo.
2. Transfer only the new set to the spare card. Use PROJECT → CHANGE PROJECT
   to load the filled copy. Check for checksum, file, memory or sample errors.
3. Play the picked patterns in each target bank. Confirm 64 steps at 1×,
   four bars looping, the expected tempo and full hits without clicks.
   Check the Flex defaults, including any reused sounds.
4. Check the other banks against the controls. Confirm unpicked patterns
   keep their sounds and trigs, and original slots and arrangements remain.
5. Stop playback and wait for card activity to finish. Power-cycle, load
   the filled copy again with CHANGE PROJECT and repeat steps 2–4.
   Prefer CHANGE PROJECT to RELOAD PROJECT because the copied `.strd`
   snapshots still hold the previous material.
6. **Michael's hardware check for Reload Part.** On a picked pattern,
   note the new Flex assignments. Temporarily change one filled track's
   slot without saving, then use Reload Part. Expect the new kit to
   return, including percussion if used. Check the slots and play the
   pattern again. Record whether Reload Part was available and whether
   the expected sounds returned. This is unverified on MKII OS 1.40C.

   For bank 2, Part 1, keep separate private copies of `bank02.work`
   from before and after Reload Part. Record the before and after values
   at bank offset `0x9B4B2` and working Part 1 offset `+0x1B`, even if
   unchanged. Note any sync or save between captures. Both bytes have
   [unknown meanings](existing-project.md#saved-parts-and-project-snapshots).
