from gymnasium.envs.registration import register, registry

env_id = "FullyAssociativeCache-v0"

if env_id in registry:
    del registry[env_id]

register(
    id="FullyAssociativeCache-v0",
    entry_point="envs.my_env:FullyAssociativeCache",
)