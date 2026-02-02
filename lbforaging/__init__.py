from gym.envs.registration import registry, register, make, spec
from itertools import product

sizes = range(5, 21)
players = range(2, 21)
foods = range(1, 11)
max_food_level = [None, 1]
coop = [True, False]
partial_obs = [True, False]

for s, p, f, c in product(sizes, players, foods, coop):
    register(
        id="Foraging-{0}x{0}-{1}p-{2}f{3}-v0".format(s, p, f, "-coop" if c else ""),
        entry_point="lbforaging.foraging:ForagingEnv",
        kwargs={
            "players": p,
            "max_player_level": 3,
            "field_size": (s, s),
            "max_num_food": f,
            "max_food_level": None,
            "sight": s,
            "max_episode_steps": 50,
            "force_coop": c,
        },
    )

for s, p, f, mfl, c, po in product(sizes, players, foods, max_food_level, coop, partial_obs):
    register(
        id="Foraging{4}-{0}x{0}-{1}p-{2}f{3}{5}-v2".format(s, p, f, "-coop" if c else "", "-2s" if po else "", "-ind" if mfl else ""),
        entry_point="lbforaging.foraging:ForagingEnv",
        kwargs={
            "players": p,
            "max_player_level": 3,
            "field_size": (s, s),
            "max_food_level": mfl,
            "max_num_food": f,
            "sight": 2 if po else s,
            "max_episode_steps": 50,
            "force_coop": c,
            "grid_observation": False,
        },
    )

def grid_registration():
    for s, p, f, mfl, c in product(sizes, players, foods, max_food_level, coop):
        for sight in [2, s]: #range(1, s + 1):
            register(
                id="Foraging-grid{4}-{0}x{0}-{1}p-{2}f{3}{5}-v2".format(s, p, f, "-coop" if c else "", "" if sight == s else f"-{sight}s", "-ind" if mfl else ""),
                entry_point="lbforaging.foraging:ForagingEnv",
                kwargs={
                    "players": p,
                    "max_player_level": 3,
                    "field_size": (s, s),
                    "max_food_level": mfl,
                    "max_num_food": f,
                    "sight": sight,
                    "max_episode_steps": 50,
                    "force_coop": c,
                    "grid_observation": True,
                },
            )
