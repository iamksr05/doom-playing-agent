import torch

from submission.model import ContextActorCritic, INPUT_DIM, INPUT_DIM_V2, KEY_FLAGS_START


def test_router_remembers_observations_per_episode_and_samples_selected_expert():
    torch.manual_seed(123)
    net = ContextActorCritic(16, 9, ['v1', 'v2'])
    # Route to expert 1 after collecting a blue key; this isolates routing from fit quality.
    with torch.no_grad():
        net.router.weight.zero_()
        net.router.bias.copy_(torch.tensor([1., 0.]))
        net.router.weight[1, 6] = 2.
    state = net.initial_state(2, 'cpu')
    x = torch.zeros(2, INPUT_DIM_V2)
    x[1, KEY_FLAGS_START] = 1
    _, _, _, state = net.sample_step(x, state)
    x.zero_()
    generator = torch.Generator().manual_seed(65)
    action, _, _, state = net.sample_step(x, state, generator)
    a = net.experts[0](x[:1, :INPUT_DIM])[0]
    b = net.experts[1](x[1:])[0]
    expected = torch.bernoulli(torch.cat([a, b]).sigmoid(), generator=torch.Generator().manual_seed(65))
    assert torch.equal(action, expected)
    assert net.router(state).argmax(-1).tolist() == [0, 1]
    assert net.router(net.initial_state(2, 'cpu')).argmax(-1).tolist() == [0, 0]
