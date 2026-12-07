import gymnasium as gym
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from gymnasium.spaces import MultiDiscrete, Box, Dict
import numpy as np
from PIL import Image, ImageDraw
import pygame

from classes.repeated_space import RepeatedCustom
from classes.attention_encoder import SELF

from environments.SpaceWar_constants import *
from environments.SpaceWar_objects import Missile, Ship
from environments.physics_features import (
    extract_missile_features_list_np,
    extract_opp_features_np,
    extract_self_features_np,
    physics_feature_dims,
)

class SW_1v1_env(MultiAgentEnv):
    def __init__(self, env_config={}):
        super().__init__()
        self.maxTime = env_config.get('ep_length', DEFAULT_MAX_TIME)
        self.repeats = int(env_config.get('speed', 1))
        self.speed = 1
        self.size = env_config.get('render_size', DEFAULT_RENDER_SIZE)
        self.egocentric = env_config.get('egocentric', True)
        self.augment_obs = env_config.get('aug_obs', self.egocentric)
        # Opt-in deterministically scaled Keplerian/lead-aim/CPA/hyperspace features (preserves master defaults)
        self.physics_obs = env_config.get('physics_obs', False)
        self.hs_reentry_fix = env_config.get('hs_reentry_fix', True)
        self.compact_missile_buffer = env_config.get('compact_missile_buffer', self.physics_obs)
        self.random_orbit_prob = env_config.get('random_orbit_prob', 0.0) # For 'curriculum' training
        self.asymmetric_res_prob = env_config.get('asymmetric_res_prob', 0.0) # Independent per-ship resource sampling
        # Controls zero-ammo early truncation:
        #   None (default): legacy master behavior (enabled iff random_orbit_prob > 0)
        #   "random_orbit_only": enabled only on random-orbit starts so Classic starts practice post-ammo survival
        #   bool: explicitly force True or False on every episode
        self.allow_early_ammo_trunc = env_config.get('allow_early_ammo_trunc', None)
        # When True, time-limit / zero-ammo draws end as terminated=True (not truncated=True) so RLlib GAE
        # does not bootstrap V(s_{t+1}) past a finite-horizon game-ending draw.
        self.terminate_on_draw = env_config.get('terminate_on_draw', False)
        self._is_random_orbit = False
        self.next_random_orbit_prob = None
        assert (self.egocentric==True or self.augment_obs==False), "Augmentated observations supported for ego. obs. only"
        assert (self.augment_obs==True or self.physics_obs==False), "physics_obs requires aug_obs=True"
        # Traditional (stochastic) hyperspace behavior
        self.stochastic_hspace = env_config.get('stochastic_hspace', False)
        self.metadata['render_modes'].append('rgb_array')
        self.render_mode = 'rgb_array'
        # nop/thrust, nop/left/right, npo/shoot
        self.action_spaces = {i: MultiDiscrete([2,3,2,2]) for i in range(2)}
        # Observation spaces; fixed and variable
        if self.compact_missile_buffer:
            # Tight active-missile buffer derived dynamically from missile lifetime & reload cadence
            ticks_alive = int(np.ceil(MISSILE_LIFE / self.speed))
            ticks_between_shots = int(np.ceil(MISSILE_RELOAD_TIME / self.speed)) + 1
            self.max_active_missiles = min(NUM_MISSILES, int(np.ceil(ticks_alive / ticks_between_shots)))
        else:
            self.max_active_missiles = NUM_MISSILES
        if self.physics_obs:
            s_dim, o_dim, m_dim = physics_feature_dims(use_physics=True, hs_reentry_fix=self.hs_reentry_fix)
            missile_space = Box(-10.0, 10.0, shape=(m_dim,))
            self.missile_space = RepeatedCustom(missile_space, self.max_active_missiles)
            self.observation_spaces = {i: Dict({
                SELF: Box(-10.0, 10.0, shape=(s_dim,)),
                "opponent": Box(-10.0, 10.0, shape=(o_dim,)),
                "missiles_friendly": self.missile_space, # Friendly missiles
                "missiles_hostile": self.missile_space # Hostile missiles
            }) for i in range(2)}
        else:
            missile_space = Box(-1,1,shape=(Missile.REPR_SIZE+Missile.AUG_DIM*self.augment_obs,))
            self.missile_space = RepeatedCustom(missile_space, self.max_active_missiles)
            self.observation_spaces = {i: Dict({
                SELF: Box(-1,1,shape=(Ship.REPR_SIZE+Ship.ALL_AUG_DIM*self.augment_obs,)), 
                "opponent": Box(-1,1,shape=(Ship.REPR_SIZE+Ship.OTHER_AUG_DIM*self.augment_obs,)),
                "missiles_friendly": self.missile_space, # Friendly missiles
                "missiles_hostile": self.missile_space # Hostile missiles
            }) for i in range(2)}
        self.agents = list(self.observation_spaces.keys())
        
    def get_obs(self):
        obs = {}
        for i in range(2):
            ego = self.playerShips[i] if self.egocentric else None
            s_raw = self.playerShips[i].get_obs(ego, self.augment_obs)
            o_raw = self.playerShips[(i+1)%2].get_obs(ego, self.augment_obs)
            mf_raw = [m.get_obs(ego, self.augment_obs) for m in self.missiles[i]]
            mh_raw = [m.get_obs(ego, self.augment_obs) for m in self.missiles[(i+1)%2]]
            if self.physics_obs:
                s_feat = extract_self_features_np(s_raw, o_raw, use_physics=True, hs_reentry_fix=self.hs_reentry_fix)
                o_feat = extract_opp_features_np(s_raw, o_raw, use_physics=True, hs_reentry_fix=self.hs_reentry_fix)
                mf_feat = extract_missile_features_list_np(mf_raw, s_raw, o_raw, use_physics=True)
                mh_feat = extract_missile_features_list_np(mh_raw, s_raw, o_raw, use_physics=True)
                obs[i] = {
                    SELF: s_feat,
                    "opponent": o_feat,
                    "missiles_friendly": self.missile_space.encode_obs(mf_feat),
                    "missiles_hostile": self.missile_space.encode_obs(mh_feat),
                }
            else:
                obs[i] = {
                    SELF: s_raw,
                    "opponent": o_raw,
                    "missiles_friendly": self.missile_space.encode_obs(mf_raw),
                    "missiles_hostile": self.missile_space.encode_obs(mh_raw),
                }
        for p in [0,1]:
            for k, v in obs[p].items():
                assert not np.isnan(v).any(), f"NaN in obs {k}"
        return obs
    def get_keymap(self): # Set multidiscrete 
        return {0: {pygame.K_UP: (0,1,False), # Action, Value, hold_disallowed (qol)
                pygame.K_LEFT: (1,1,False), pygame.K_RIGHT: (1,2,False),
                pygame.K_DOWN: (2,1,False),
                pygame.K_SPACE: (3,1,False),
                "default": 0},
                1: {pygame.K_w: (0,1,False), # Action, Value, hold_disallowed (qol)
                pygame.K_a: (1,1,False), pygame.K_d: (1,2,False),
                pygame.K_s: (2,1,False),
                pygame.K_q: (3,1,False),
                "default": 0},
                }
                
    def random_orbits(self):
        '''
            Generate a pair of opposing orbits, and randomly perturb some other things.
        '''
        position = self.rng.uniform(-WRAP_BOUND,WRAP_BOUND, (2,))
        r = self.rng.uniform(0.4, 1)**.5 * WRAP_BOUND # Nothing too close, we don't want to waste episodes on trivial outcomes
        p_ang = self.rng.uniform(0, 2*np.pi)
        position = np.array([np.cos(p_ang), np.sin(p_ang)]) * r
        dist_zero = (position**2).sum()**.5
        # Set velocity (perpendicular to angle to star)
        g = GRAV_CONST
        r_p = self.rng.uniform(low=max(PLAYER_SIZE*2+STAR_SIZE, r/2), high=r)
        ecc = (r - r_p) / (r + r_p)
        # velocity at apocentre is sqrt((1-e) * GM / ((1+e) * r_a))
        v_magnitude = ((1-ecc) * g / ((1+ecc)*r))**.5
        v_angle = np.arctan2(position[1],position[0]) + np.pi/2 * np.sign(self.rng.random()-0.5)
        # Store velocity and position
        pos_1 = position
        vel_1 = np.array([np.cos(v_angle), np.sin(v_angle)]) * v_magnitude
        facing_1 = self.rng.uniform(0, 360)
        pos_2 = -position # Opposite side of the star
        vel_2 = -vel_1
        facing_2 = facing_1 + 180
        self.playerShips = [
            Ship(pos_1, facing_1, vel=vel_1, stochastic_hspace=self.stochastic_hspace),
            Ship(pos_2, facing_2, vel=vel_2, stochastic_hspace=self.stochastic_hspace)
        ]
        if self.asymmetric_res_prob > 0.0 and self.rng.random() < self.asymmetric_res_prob:
            for p in self.playerShips:
                p.stored_missiles = np.ceil(NUM_MISSILES * self.rng.uniform(0.05, 1))
                p.h_charges = np.ceil(HYPERSPACE_CHARGES * self.rng.uniform(0.05, 1))
                p.fuel = np.ceil(SHIP_FUEL * self.rng.uniform(0.25, 1))
        else:
            stored_missiles = np.ceil(NUM_MISSILES * self.rng.uniform(0.05,1))
            h_charges = np.ceil(HYPERSPACE_CHARGES * self.rng.uniform(0.05,1))
            fuel = np.ceil(SHIP_FUEL * self.rng.uniform(0.25,1))
            for p in self.playerShips:
                p.stored_missiles = stored_missiles
                p.h_charges = h_charges
                p.fuel = fuel
    
    def reset(self, seed=None, options={}):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif not hasattr(self, 'rng'):
            self.rng = np.random.default_rng()
        self.missiles = [[],[]] # x, y, vx, vy
        self.time = 0
        self.terminated = False # for rendering purposes
        self.last_acts = [[0,0,0],[0,0,0]]
        ro_prob = self.next_random_orbit_prob if self.next_random_orbit_prob is not None else self.random_orbit_prob
        self.next_random_orbit_prob = None
        if options and 'random_orbit_prob' in options:
            ro_prob = options['random_orbit_prob']
        if self.rng.random() < ro_prob:
            # Should give agents more diverse experience when training
            self._is_random_orbit = True
            self.random_orbits()
        else:
            self._is_random_orbit = False
            self.playerShips = [
                Ship(np.array([-.5, -.5]) * WRAP_BOUND, 0., stochastic_hspace=self.stochastic_hspace),
                Ship(np.array([.5, .5]) * WRAP_BOUND, 180., stochastic_hspace=self.stochastic_hspace)
            ]
        return self.get_obs(), {}
        
    def update(self, actions):
        self.time += 1 * self.speed
        self.last_acts = actions # for rendering
        # Thrust is acc times anguv
        eliminated = set()
        for i, ship, in enumerate(self.playerShips):
            ship.update(actions[i], self.missiles[i], self.speed, rng=self.rng)
            if (np.linalg.norm(ship.pos, 2) < PLAYER_SIZE):
                self.terminated = True;
                self.rewards[i] = -1
                self.rewards[(i+1)%2] = 1
                eliminated.add(i)
        # Update missiles
        for m in self.missiles:
            for i in reversed(range(len(m))):
                si,d = m[i].update(self.playerShips, self.speed) # Return hit_obj
                if (d):
                    del m[i]
                if (si != -1):
                    self.terminated = True
                    self.rewards[si] = -1
                    self.rewards[(si+1)%2] = 1
                    eliminated.add(si)
        if (len(eliminated)==2):
            self.rewards[0]=self.rewards[1]=0 # Handle the edge case where both ships are killed

    def step(self, actions):
        self.rewards = {0:0,1:0}
        if self.allow_early_ammo_trunc is None:
            can_ammo_trunc = (self.random_orbit_prob > 0)
        elif self.allow_early_ammo_trunc == "random_orbit_only":
            can_ammo_trunc = self._is_random_orbit
        else:
            can_ammo_trunc = bool(self.allow_early_ammo_trunc)
        draw_end = False
        for _ in range(self.repeats):
            self.update(actions)
            # Early stop when both participants run out of ammo, only when enabled for this episode
            draw_end = (self.time >= self.maxTime) or (
                can_ammo_trunc
                and (len(self.missiles[0]) + len(self.missiles[1]) == 0)
                and (self.playerShips[0].stored_missiles == 0)
                and (self.playerShips[1].stored_missiles == 0)
            )
            if self.terminated or draw_end:
                break
        if draw_end and not self.terminated and self.terminate_on_draw:
            self.terminated = True
            truncated = False
        else:
            truncated = draw_end and not self.terminated
        return self.get_obs(), self.rewards, {"__all__": self.terminated}, {"__all__": truncated}, {}
        
    def render(self): # Display the environment state
        ego = None
        dim = self.size
        hdim=dim/2
        ssz = STAR_SIZE * dim
        msz = 3
        img = Image.new('RGB', (dim, dim), color='black')
        draw = ImageDraw.Draw(img)
        # Draw the star (drawn by player ship if egocentric rendering is active)
        if (ego is None):
            for i in range(2):
                ss = np.random.uniform(-1.0, 1.0, 2) * ssz/2
                draw.line((hdim+ss[0], hdim+ss[1], hdim-ss[0], hdim-ss[1]), fill='white', width=1)
            # Draw the wrapping radius 
            rs = (1-WRAP_BOUND) * hdim
            draw.rectangle((rs,rs,dim-rs,dim-rs), outline='white')
        # Draw the player
        for i, ship in enumerate(self.playerShips):
            ship.render(draw, dim, hdim, ssz, self.terminated, reward=self.rewards[i], ego=ego)
        # Draw the missiles
        for m in self.missiles[0]:
            m.render(draw, hdim, msz, self.speed, ego=ego)
        for m in self.missiles[1]:
            m.render(draw, hdim, msz, self.speed, ego=ego, c="orange")
        # Rotate 90 degrees for easier viewing when using egocentric rendering
        if (self.egocentric):
            img = img.rotate(90)
            draw = ImageDraw.Draw(img)
        # Draw the time
        draw.text((10, img.height-60), f"Time: {self.time}/{self.maxTime}", (255, 255, 255))
        return img
