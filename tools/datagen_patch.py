# Patches a COPY of src/main.rs for label generation: prints "info depth D score cp S" per iteration
# and a "board <64 values> <w|b> <castle> <ep>" command (both used by /memory/gen_data.py). Never commit.
# Usage: python3 datagen_patch.py PATH/TO/main.rs
import sys
p = sys.argv[1]
s = open(p).read()
a = '                    if let Some((_, m)) = iter_best {\n                        if depth >= 4 {'
assert s.count(a) == 1, 'iter_best anchor'
s = s.replace(a, '                    if let Some((sc, m)) = iter_best {\n                        writeln!(out, "info depth {} score cp {}", depth, sc).ok();\n                        if depth >= 4 {')
b = '            "quit" => break,'
assert s.count(b) == 1, 'quit anchor'
s = s.replace(b, '''            "board" => {
                let cells: Vec<String> = pos.b.iter().map(|v| v.to_string()).collect();
                writeln!(out, "board {} {} {} {}", cells.join(" "), if pos.white { "w" } else { "b" }, pos.castle, pos.ep).ok();
            }
''' + b)
open(p, 'w').write(s)
print('patched', p)
