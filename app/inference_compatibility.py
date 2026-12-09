"""Inference fingerprints compatible across submission metadata and reward changes."""

STAGE_4_IMPLEMENTATION = "84d7892c727e2f613b97d5aaf7764b4aa5228a92bf67a5f21f0a5b5e9934e235"
DISCOVERY_SOURCE_IMPLEMENTATION = "ca522968c11f267afafaa67dcdb5544b9326dd7deb66b7a6ebc106b3ae0c2b92"
AUTOMATIC_REWARDS_IMPLEMENTATION = "c62dca6566161d50d80f07856034763fff88b3743677c5700a581c9a7eb4752c"

COMPATIBLE_PRIOR = {
    DISCOVERY_SOURCE_IMPLEMENTATION: (STAGE_4_IMPLEMENTATION,),
    AUTOMATIC_REWARDS_IMPLEMENTATION: (STAGE_4_IMPLEMENTATION, DISCOVERY_SOURCE_IMPLEMENTATION),
}


def implementation_matches(saved, current):
    """Allow the reviewed metadata-only change without accepting future implementation changes."""
    return saved == current or saved in COMPATIBLE_PRIOR.get(current, ())
