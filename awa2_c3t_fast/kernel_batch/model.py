import torch
from clean_baseline.sscbm import CleanSSCBM
from ..models import SinglePassStageA, use_single_pass
from ..common import require


class BatchedStageA(SinglePassStageA):
    def _forward(self, x, *args, **kwargs):
        require(kwargs.get('latent') is None, 'image-only native training path required')
        self._current_image, self._layer4_map = x, None
        try:
            feature = self.pre_concept_model(x)
            generators = self.concept_context_generators
            weight = torch.cat([g[0].weight for g in generators], dim=0)
            bias = torch.cat([g[0].bias for g in generators])
            contexts = generators[0][1](torch.nn.functional.linear(feature, weight, bias).reshape(-1, 85, 64))
            probabilities = self.sigmoid(self.concept_prob_generators[0](contexts).squeeze(-1))
            kwargs.update(latent=(contexts, probabilities), output_interventions=True, output_embeddings=True)
            values = CleanSSCBM._forward(self, x, *args, **kwargs)
            self.effective_intervention_mask, self.last_contexts = values[4], values[5:7]
            return values
        finally:
            self._current_image = self._layer4_map = None

    def predict_concepts_from_feature_embedding(self, image_feature, c_embedding):
        batch, height, width, channels = image_feature.shape
        heatmap = torch.bmm(image_feature.reshape(batch, height*width, channels), c_embedding.transpose(1, 2))
        heatmap = heatmap.reshape(batch, height, width, 85).permute(0, 3, 1, 2)
        result = self.pooling(heatmap).squeeze()
        if result.ndim == 1:
            result = result.unsqueeze(0)
        return self.sigmoid(result)


def batched(model):
    model = use_single_pass(model)
    require(model.shared_prob_gen and len(model.concept_context_generators) == 85, 'unexpected context interface')
    require(all(type(g[0]) is torch.nn.Linear and type(g[1]) is torch.nn.LeakyReLU
                and g[1].negative_slope == .01 for g in model.concept_context_generators),
            'batched path only supports the original native Linear/LeakyReLU modules')
    model.__class__ = BatchedStageA
    return model
