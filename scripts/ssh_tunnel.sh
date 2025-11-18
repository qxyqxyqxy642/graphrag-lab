#!/usr/bin/env bash
ssh -f -N -L 17474:localhost:7474 -L 17687:localhost:7687 agent@100.120.128.127 <<'HERE'
Here
EOF && chmod +x scripts/ssh_tunnel.sh && ./scripts/ssh_tunnel.sh
