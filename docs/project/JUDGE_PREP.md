# Desk review: explain and demonstrate

**What did you build?** A neural policy and custom PPO training/evaluation pipeline.
ViZDoom runs DOOM; the organizers' doom_env converts the game into official sensor
observations and applies nine-button actions. We did not build or replace that wrapper.

**What does the agent see?** Each PPO actor reads 465 values from the rays and vitals. A separate 42-parameter router keeps 20 presence indicators for previously observed ray categories, inventory flags and visible entities. A learned linear classifier selects an actor from this history. All selected button probabilities come from trained parameters.

**How did you train the router?** We played each of 368 training maps once using a randomly chosen expert. The training manifest labelled key-progression episodes. We fitted the router on 8,758 sampled sensor histories, then froze it. Inference receives only official observations. This is supervised routing on top of reinforcement-learned actors.

**What is PPO?** We let the policy play, estimate which choices were better than
expected using a value network, then change action probabilities. PPO clips its
policy objective to discourage excessively large changes on the same batch. This
is not a guarantee against performance regressions, which our checkpoint curves show.

**Why use two policies?** Fine-tuning one network repeatedly traded door performance for key-search performance. A second PPO expert and a small learned router preserved useful behavior across tasks. The full checkpoint has 154,942 parameters. The router remembers what kinds of objects it has sensed during an episode. It does not store door coordinates.

**Why mixed training?** Navigation-only training did not teach combat. Task sampling
exposes one policy to navigation, key progression and combat while keeping evaluation
layouts separate. This is a curriculum by task mixture, not an automatic difficulty
schedule.

**Is the reward the judge's score?** No. The judge's weights are hidden. Our shaping
provides learning signals, and we report exits, keys, doors, kills and deaths separately.

**Does a validator pass mean it wins?** No. It checks contract compliance, actions,
latency and resources. Gameplay is measured with repeated episodes on held-out layouts.

**Is this zero-shot?** The weights do not update during evaluation. New geometry can
still cause failure. Repeated validation selection and historical navigation test
exposure limit what can be claimed about generalization. No hidden organizer maps
were available to us.

**What is the USP?** Learned routing between PPO experts, tested with paired seeds and public episode-level evidence. Present measured strengths and failures;
do not claim novel memory improves performance when the evidence says otherwise.

Demo: show the final results JSON and a selected success AND failure replay. Explain
observations -> policy -> nine buttons -> four game ticks -> new observations. Keep the
validator output separate from gameplay evidence. All exact commands and checkpoint
hashes belong in the final results report.
