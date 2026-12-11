import numpy as np

# Constants
WRAP_BOUND = .5**.5 # x/y distance from star at which wrapping occurs 

NUM_MISSILES = 32
MISSILE_VEL = 1/256.
MISSILE_LIFE = 96
MISSILE_RELOAD_TIME = 16

SHIP_FUEL = 1024 # How many timesteps can the ship thrust for?

SHIP_TURN_RATE = 1/16 * 180/np.pi       # About 3.6 degrees
SHIP_ACC = 1/131072 * WRAP_BOUND * 2    # About 5E-6
GRAV_CONST = 9.5E-7 * .5**.5 * 2        # About 1.3E-6

DEFAULT_MAX_TIME = 4096

DEFAULT_RENDER_SIZE = 750
PLAYER_SIZE = .02 # Player size
STAR_SIZE = .01 # Star size

HYPERSPACE_CHARGES = 8 # How many times can the ship enter hyperspace?
HYPERSPACE_RECHARGE = 224 # Time for hyperspace to recharge after activation (12 seconds)
HYPERSPACE_REENTRY = 96 # Time after re-entering (5 seconds)

S_HSPACE_MAXSPEED = 1/131072 * 256 * WRAP_BOUND * 2 # Maximum speed when leaving hyperspace, when stochastic hyperspace is enabled

# A ship fires at most once every MISSILE_RELOAD_TIME + 1 ticks, so at most this many of its missiles are alive at once.
MAX_ACTIVE_MISSILES = int(np.ceil(MISSILE_LIFE / (MISSILE_RELOAD_TIME + 1))) # 6
