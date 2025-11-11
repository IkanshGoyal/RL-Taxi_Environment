import numpy as np
import pygame
from typing import Optional
from io import StringIO
from contextlib import closing

MAP = [
    "+-------------+",
    "|R: : : | : :G|",
    "| : : : | : : |",
    "| : : : : : : |",
    "| : | : : : : |",
    "| : | : : : : |",
    "| : | : : | : |",
    "|Y: : : : | :B|",
    "+-------------+",
]

WINDOW_SIZE = (650, 450)

class TaxiEnv:
    metadata = {"render_fps": 4}

    def __init__(self, render_mode: Optional[str] = None):
        self.desc = np.asarray(MAP, dtype="c")
        self.grid_size = 7
        self.locs = [(0, 0), (0, 6), (6, 0), (6, 6)]  # R, G, Y, B
        self.locs_colors = [(255,0,0), (0,255,0), (255,255,0), (0,0,255)]

        self.num_states = self.grid_size * self.grid_size * 5 * 4
        self.num_actions = 6
        self.P = {state: {a: [] for a in range(self.num_actions)} for state in range(self.num_states)}
        self.initial_state_distrib = np.zeros(self.num_states)

        # Transition table
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                for pass_idx in range(5):
                    for dest_idx in range(4):
                        state = self.encode(row, col, pass_idx, dest_idx)
                        if pass_idx < 4 and pass_idx != dest_idx:
                            self.initial_state_distrib[state] += 1
                        for action in range(self.num_actions):
                            new_row, new_col, new_pass_idx = row, col, pass_idx
                            reward = -1
                            done = False
                            taxi_loc = (row, col)

                            # Movement
                            if action == 0: new_row = min(row + 1, self.grid_size - 1)
                            elif action == 1: new_row = max(row - 1, 0)
                            elif action == 2 and self.desc[1 + row, 2 * col + 2] == b":":
                                new_col = min(col + 1, self.grid_size - 1)
                            elif action == 3 and self.desc[1 + row, 2 * col] == b":":
                                new_col = max(col - 1, 0)
                            # Pickup
                            elif action == 4:
                                if pass_idx < 4 and taxi_loc == self.locs[pass_idx]:
                                    new_pass_idx = 4
                                else:
                                    reward = -10
                            # Dropoff
                            elif action == 5:
                                if taxi_loc == self.locs[dest_idx] and pass_idx == 4:
                                    new_pass_idx = dest_idx
                                    done = True
                                    reward = 20
                                elif taxi_loc in self.locs and pass_idx == 4:
                                    new_pass_idx = self.locs.index(taxi_loc)
                                else:
                                    reward = -10

                            new_state = self.encode(new_row, new_col, new_pass_idx, dest_idx)
                            self.P[state][action].append((1.0, new_state, reward, done))

        self.initial_state_distrib /= self.initial_state_distrib.sum()
        self.action_space = self.num_actions
        self.observation_space = self.num_states

        self.render_mode = render_mode
        self.window = None
        self.clock = None
        self.cell_size = (WINDOW_SIZE[0] / self.desc.shape[1], WINDOW_SIZE[1] / self.desc.shape[0])
        self.taxi_imgs = None
        self.passenger_img = None
        self.destination_img = None
        self.background_img = None
        self.median_horiz = None
        self.median_vert = None
        self.taxi_orientation = 0
        self.lastaction = None

    # Encode/Decode
    def encode(self, taxi_row, taxi_col, pass_loc, dest_idx):
        i = taxi_row * self.grid_size + taxi_col
        i = i * 5 + pass_loc
        i = i * 4 + dest_idx
        return i

    def decode(self, i):
        dest_idx = i % 4
        i //= 4
        pass_idx = i % 5
        i //= 5
        taxi_col = i % self.grid_size
        i //= self.grid_size
        taxi_row = i
        return taxi_row, taxi_col, pass_idx, dest_idx

    def step(self, a):
        transitions = self.P[self.s][a]
        p, s, r, d = transitions[0]

        taxi_row, taxi_col, pass_idx, dest_idx = self.decode(self.s)
        mask = self.action_mask(self.s)
        if mask[a] == 0:
            valid_actions = [i for i in range(len(mask)) if mask[i] == 1]
            a = np.random.choice(valid_actions)
            p, s, r, d = self.P[self.s][a][0]

        self.s = s
        self.lastaction = a
        if self.render_mode == "human":
            self.render()
        return self.s, r, d, {"prob": p}

    def action_mask(self, state):
        taxi_row, taxi_col, pass_idx, dest_idx = self.decode(state)
        mask = np.zeros(6, dtype=np.int8)
        if taxi_row < self.grid_size - 1: mask[0] = 1
        if taxi_row > 0: mask[1] = 1
        if taxi_col < self.grid_size - 1 and self.desc[1 + taxi_row, 2 * taxi_col + 2] == b":": mask[2] = 1
        if taxi_col > 0 and self.desc[1 + taxi_row, 2 * taxi_col] == b":": mask[3] = 1
        if pass_idx < 4 and (taxi_row, taxi_col) == self.locs[pass_idx]: mask[4] = 1
        if pass_idx == 4 and ((taxi_row, taxi_col) == self.locs[dest_idx] or (taxi_row, taxi_col) in self.locs): mask[5] = 1
        return mask

    def reset(self):
        self.s = np.random.choice(range(self.num_states), p=self.initial_state_distrib)
        self.lastaction = None
        self.taxi_orientation = 0
        if self.render_mode == "human": self.render()
        return self.s

    def render(self):
        if self.render_mode is None: return
        if self.window is None:
            pygame.init()
            pygame.display.set_caption("Taxi 7x7")
            self.window = pygame.display.set_mode(WINDOW_SIZE)
            self.clock = pygame.time.Clock()

        # Load assets once
        if self.taxi_imgs is None:
            files = ["img/cab_front.png","img/cab_rear.png","img/cab_right.png","img/cab_left.png"]
            self.taxi_imgs = [pygame.transform.scale(pygame.image.load(f), self.cell_size) for f in files]
        if self.passenger_img is None:
            self.passenger_img = pygame.transform.scale(pygame.image.load("img/passenger.png"), self.cell_size)
        if self.destination_img is None:
            self.destination_img = pygame.transform.scale(pygame.image.load("img/hotel.png"), self.cell_size)
        if self.background_img is None:
            self.background_img = pygame.transform.scale(pygame.image.load("img/taxi_background.png"), self.cell_size)
        if self.median_horiz is None:
            files = ["img/gridworld_median_left.png","img/gridworld_median_horiz.png","img/gridworld_median_right.png"]
            self.median_horiz = [pygame.transform.scale(pygame.image.load(f), self.cell_size) for f in files]
        if self.median_vert is None:
            files = ["img/gridworld_median_top.png","img/gridworld_median_vert.png","img/gridworld_median_bottom.png"]
            self.median_vert = [pygame.transform.scale(pygame.image.load(f), self.cell_size) for f in files]

        # Draw
        for y in range(self.desc.shape[0]):
            for x in range(self.desc.shape[1]):
                self.window.blit(self.background_img, (x*self.cell_size[0], y*self.cell_size[1]))
                if self.desc[y][x] == b"|":
                    self.window.blit(self.median_vert[1], (x*self.cell_size[0], y*self.cell_size[1]))
                elif self.desc[y][x] == b"-":
                    self.window.blit(self.median_horiz[1], (x*self.cell_size[0], y*self.cell_size[1]))

        taxi_row, taxi_col, pass_idx, dest_idx = self.decode(self.s)
        if pass_idx < 4:
            self.window.blit(self.passenger_img, self.get_surf_loc(self.locs[pass_idx]))
        dest_loc = self.get_surf_loc(self.locs[dest_idx])
        taxi_loc = self.get_surf_loc((taxi_row, taxi_col))
        self.window.blit(self.taxi_imgs[self.taxi_orientation], taxi_loc)
        self.window.blit(self.destination_img, dest_loc)

        pygame.display.update()
        self.clock.tick(self.metadata["render_fps"])

    def get_surf_loc(self, loc):
        return (loc[1]*2+1)*self.cell_size[0], (loc[0]+1)*self.cell_size[1]

    def close(self):
        if self.window is not None:
            pygame.quit()
