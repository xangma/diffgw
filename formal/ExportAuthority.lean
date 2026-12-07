import WaveformAuthority

def main : IO Unit := do
  let data ← IO.ofExcept WaveformAuthority.exportJson
  IO.println data.compress
