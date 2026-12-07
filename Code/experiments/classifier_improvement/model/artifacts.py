"""Artifact identities for the received Issue #32 experiments."""

from wildquest.inference.model_artifacts import (
    FROZEN_TRAINING, RECIPE, checkpoint_data, resolve_artifact as resolve_checkpoint_artifact,
)

RECEIVED = {
    "efficientnet_b0_224_recipe": (
        "b51d7d378c2237b0db12c2ed000fe620d3ccde38121f8d494b3796e7f051cdb1",
        "0ad6935da966ddee6950bd7fffea3273ac2d331b1ae429c13f8de83e52e8b953",
    ),
    "convnext_small_224_v1": (
        "dd8d1493de2370190081fc8a783fee15b02ae92ac74dcb226e613962aebb4fd9",
        "c3eb76a5ced0c56469337c367b243093f6fc7dfdc1c49b1455c418732556a61c",
    ),
    "convnext_small_384_v1": (
        "110f4846f6faf33284fb344cc4d7f390d80c450135b15301414e8a3c48a74e6f",
        "b66aaee1b3f5c7be137bd725648d31b5fa87ba76b74d743c71a7392df71f6443",
    ),
}

def resolve_artifact(path, species, expected_sha256=None):
    return resolve_checkpoint_artifact(path, species, expected_sha256, received=RECEIVED)
