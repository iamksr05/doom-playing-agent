# Starter-map replays

The selected routed policy reached 18 exits in 20 episodes, with two timeouts. These two recorded examples were played back in ViZDoom and matched the [verification record](../replay_verification.json).

| File | Environment seed | Outcome | Decisions |
|---|---:|---|---:|
| two_rooms_ep0_seed1000.lmp | 0 | Exit | 133 |
| two_rooms_ep2_seed1002.lmp | 2 | Timeout | 525 |

The older two_rooms_ep1_seed1001.lmp is a historical timeout from the previous MLP. For a live demonstration of the selected policy, run from the repository root:

```sh
.venv/bin/python -m training.demo --show --seed 0 --policy-seed 1000
```
