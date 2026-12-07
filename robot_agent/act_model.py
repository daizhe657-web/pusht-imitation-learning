"""Small, locally trained ACT-style CVAE policy; no pretrained weights or downloads."""

import torch
from torch import nn


class LightACTPolicy(nn.Module):
    """Two causal RGB observations -> eight normalized absolute targets.

    Only posterior() reads expert actions, during training. forward() always uses z=0.
    The output is current position plus a predicted residual, already an absolute target.
    """

    def __init__(self, history_steps=2, action_horizon=8, hidden_dim=128, latent_dim=16,
                 nheads=4, encoder_layers=2, decoder_layers=2, posterior_layers=2, dropout=.1):
        super().__init__()
        if history_steps != 2 or min(action_horizon, hidden_dim, latent_dim, nheads, encoder_layers, decoder_layers, posterior_layers) < 1:
            raise ValueError('Expected two history slots and positive architecture sizes.')
        if hidden_dim % nheads or hidden_dim % 2:
            raise ValueError('The embedding size must be even and divisible by attention heads.')
        self.history_steps, self.action_horizon = history_steps, action_horizon
        self.hidden_dim, self.latent_dim = hidden_dim, latent_dim
        self.cnn = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.visual_projection = nn.Linear(64, hidden_dim)
        self.row_position = nn.Embedding(12, hidden_dim // 2)
        self.column_position = nn.Embedding(12, hidden_dim // 2)
        self.time_position = nn.Embedding(history_steps, hidden_dim)
        self.token_type = nn.Embedding(3, hidden_dim)
        self.state_projection = nn.Linear(2, hidden_dim)
        self.latent_projection = nn.Linear(latent_dim, hidden_dim)
        self.action_queries = nn.Parameter(torch.empty(action_horizon, hidden_dim))
        nn.init.normal_(self.action_queries, std=.02)

        def encoder(count):
            layer = nn.TransformerEncoderLayer(hidden_dim, nheads, hidden_dim * 4, dropout,
                                                activation='relu', batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, count, norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False)

        self.policy_encoder = encoder(encoder_layers)
        decoder = nn.TransformerDecoderLayer(hidden_dim, nheads, hidden_dim * 4, dropout,
                                              activation='relu', batch_first=True, norm_first=True)
        self.policy_decoder = nn.TransformerDecoder(decoder, decoder_layers, norm=nn.LayerNorm(hidden_dim))
        self.action_head = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.action_head.weight); nn.init.zeros_(self.action_head.bias)
        self.posterior_encoder = encoder(posterior_layers)
        self.posterior_cls = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.posterior_position = nn.Embedding(action_horizon + 2, hidden_dim)
        self.posterior_state = nn.Linear(2, hidden_dim)
        self.posterior_action = nn.Linear(2, hidden_dim)
        self.posterior_statistics = nn.Linear(hidden_dim, latent_dim * 2)

    def posterior(self, state, actions, mask):
        if actions.shape != (state.shape[0], self.action_horizon, 2) or mask.shape != actions.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('Posterior requires [B,H,2] expert actions and a boolean [B,H] validity mask.')
        if not mask.any(dim=1).all():
            raise ValueError('Every training anchor needs at least one valid target.')
        clean_actions = torch.where(mask[..., None], actions, torch.zeros_like(actions))
        if not torch.isfinite(clean_actions).all():
            raise ValueError('Valid expert targets must be finite.')
        tokens = torch.cat([self.posterior_cls.expand(state.shape[0], -1, -1),
                            self.posterior_state(state[:, -1:, :]), self.posterior_action(clean_actions)], dim=1)
        tokens = tokens + self.posterior_position.weight[None]
        padding = torch.cat([torch.zeros(state.shape[0], 2, device=mask.device, dtype=torch.bool), ~mask], dim=1)
        encoded = self.posterior_encoder(tokens, src_key_padding_mask=padding)[:, 0]
        mu, logvar = self.posterior_statistics(encoded).chunk(2, dim=-1)
        return mu, logvar.clamp(-10, 10)

    def predict(self, image, state, z):
        batch = image.shape[0]
        if image.shape != (batch, self.history_steps, 3, 96, 96) or state.shape != (batch, self.history_steps, 2):
            raise ValueError('Expected image [B,2,3,96,96] and normalized state [B,2,2].')
        if z.shape != (batch, self.latent_dim):
            raise ValueError('Wrong latent shape.')
        feature = self.cnn(image.flatten(0, 1)).flatten(2).transpose(1, 2)
        visual = self.visual_projection(feature).reshape(batch, self.history_steps, 144, self.hidden_dim)
        spatial = torch.cat([self.row_position.weight[:, None].expand(-1, 12, -1),
                             self.column_position.weight[None].expand(12, -1, -1)], dim=-1).reshape(144, self.hidden_dim)
        visual = visual + spatial[None, None] + self.time_position.weight[None, :, None] + self.token_type.weight[0]
        states = self.state_projection(state) + self.time_position.weight[None] + self.token_type.weight[1]
        latent = self.latent_projection(z)[:, None] + self.token_type.weight[2]
        memory = self.policy_encoder(torch.cat([visual.flatten(1, 2), states, latent], dim=1))
        queries = self.action_queries[None].expand(batch, -1, -1)
        decoded = self.policy_decoder(queries, memory)
        return state[:, -1:, :] + self.action_head(decoded)

    def forward(self, image, state):
        return self.predict(image, state, torch.zeros(image.shape[0], self.latent_dim, device=state.device, dtype=state.dtype))

    def forward_train(self, image, state, actions, mask):
        mu, logvar = self.posterior(state, actions, mask)
        z = mu + torch.exp(.5 * logvar) * torch.randn_like(mu)
        return self.predict(image, state, z), mu, logvar


def masked_action_l1(prediction, target, mask):
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[-1] != 2 or mask.shape != prediction.shape[:2] or mask.dtype != torch.bool:
        raise ValueError('Expected matching [B,H,2] predictions/targets and boolean [B,H] masks.')
    count = mask.sum(dim=1)
    if torch.any(count == 0):
        raise ValueError('All anchors require a valid action.')
    error = torch.where(mask[..., None], prediction - target, torch.zeros_like(prediction))
    return (error.abs().sum(dim=(1, 2)) / (2 * count)).mean()


def act_losses(prediction, target, mask, mu, logvar, beta):
    reconstruction = masked_action_l1(prediction, target, mask)
    kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()
    return {'loss': reconstruction + beta * kl, 'reconstruction_l1': reconstruction, 'kl': kl}


def light_act_config():
    return {'model': 'LightACTPolicy', 'observation_mode': 'two_frame', 'history_steps': 2,
            'history_order': 'oldest_to_current', 'history_padding': 'repeat_episode_first_frame',
            'action_horizon': 8, 'supervised_action_steps': 8, 'action_label_start': 'current_frame',
            'action_representation': 'absolute_targets_from_current_anchor', 'sequence_tail': 'masked',
            'hidden_dim': 128, 'latent_dim': 16, 'nheads': 4, 'encoder_layers': 2,
            'decoder_layers': 2, 'posterior_layers': 2, 'dropout': .1,
            'inference_latent': 'zero', 'visual_backbone': 'small_shared_cnn_from_scratch'}
