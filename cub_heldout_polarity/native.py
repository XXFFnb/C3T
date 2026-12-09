"""Read-only functional replay of the certified native DINO-Adapter path."""
from .common import require


def backbone_state(state):
    return {k.removeprefix('pre_concept_model.'): v for k, v in state.items()
            if k.startswith('pre_concept_model.')}


def backbone_digest(state):
    import hashlib
    digest = hashlib.sha256()
    for name, value in sorted(backbone_state(state).items()):
        a = value.detach().cpu().numpy()
        digest.update(name.encode())
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def make_backbone(state):
    from torchvision.models import resnet34
    model = resnet34(weights=None)
    model.load_state_dict(backbone_state(state), strict=True)
    model.requires_grad_(False)
    return model.eval()


def pool_forward(model, images):
    import torch
    value = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    value = model.layer4(model.layer3(model.layer2(model.layer1(value))))
    return torch.flatten(model.avgpool(value), 1)


def forward(state, adapter, pool, dino):
    """Identical ordering/arithmetic to dino_sscbe.method.make_student, without construction side effects."""
    import torch
    import torch.nn.functional as F
    require(pool.device.type == dino.device.type == 'cpu', 'CPU evaluation only')
    x = F.layer_norm(dino, (768,), adapter['0.weight'], adapter['0.bias'], 1e-5)
    residual = F.linear(x, adapter['1.weight'], adapter['1.bias'])
    x = F.linear(pool+residual, state['pre_concept_model.fc.weight'], state['pre_concept_model.fc.bias'])
    contexts, probabilities = [], []
    for k in range(112):
        prefix = f'concept_context_generators.{k}.0.'
        c = F.leaky_relu(F.linear(x, state[prefix+'weight'], state[prefix+'bias']), negative_slope=.01)
        contexts.append(c.unsqueeze(1))
        probabilities.append(torch.sigmoid(F.linear(c, state['concept_prob_generators.0.weight'],
                                                    state['concept_prob_generators.0.bias'])))
    context, p = torch.cat(contexts, 1), torch.cat(probabilities, -1)
    positive, negative = context[:, :, :32], context[:, :, 32:]
    z = positive*p.unsqueeze(-1)+negative*(1-p.unsqueeze(-1))
    logits = F.linear(z.flatten(1), state['c2y_model.0.weight'], state['c2y_model.0.bias'])
    return p, logits, positive, negative
