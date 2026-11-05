#!/bin/bash

uv run --extra isaac51 python policies/cosmos3/run.py --remote-host 10.0.15.2 --task AnimalsInBinTask --headless
# uv run --extra isaac51 python policies/gr00t/run.py --remote-host 10.0.15.2 --task AnimalsInBinTask --headless
# uv run --extra isaac51 python policies/pi0_family/run.py --policy pi05 --remote-host 10.0.15.2 --task AnimalsInBinTask --headless
# uv run --extra isaac51 python policies/pi0_family/run.py --policy pi0 --remote-host 10.0.15.2 --task AnimalsInBinTask --headless
# uv run --extra isaac51 python policies/pi0_family/run.py --policy pi0_fast --remote-host 10.0.15.2 --task AnimalsInBinTask --headless

# "$PYTHON" policies/cosmos3/run.py \
#   --remote-host 10.0.15.2 \
#   --task BananaInBowlTask \
#   --headless

# "$PYTHON" policies/pi0_family/run.py \
#   --remote-host 10.0.15.2 \
#   --policy pi05 \
#   --task BananaInBowlTask \
#   --headless

# "$PYTHON" policies/gr00t/run.py \
#     --remote-host 10.0.15.2 \
#     --remote-port 5555 \
#     --task BananaInBowlTask \
#     --open-loop-horizon 8 \
#     --headless


# uv run --extra isaac51 python policies/pi0_family/run.py --policy pi05 --remote-host 10.0.15.2 --task AnimalsInBinTask --headless --output-folder-name workstation/pi05 --ws-ping-timeout 3000

