import numpy as np
import gym
from gym import spaces
import pygame
from pygame import gfxdraw
class Maze_env:
    def __init__(self,exploring_starts = False,shaped_rewards = False,size = 10,goal_state = (7,4),row =10,col=10):
        self.exploring_starts = exploring_starts
        self.shaped_rewards = shaped_rewards
        self.state = (size - 1, size - 1)
        self.goal = goal_state
        self.maze = self.create_maze(size)
        self.distances = self.cal_distances(self.goal,self.maze,size)
        self.action_space = spaces.Discrete(n=4)
        self.action_space.action_meanings = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: "RIGHT"}
        self.observation_space = spaces.MultiDiscrete([size, size])
        self.row = row
        self.col = col
        self.screen = None
        self.agent_transform = None
        self.size = size
        
    def step(self,action):
        reward = self.compute_reward(self.state, action)
        self.state = self.get_next_state(self.state, action)
        done = self.state == self.goal
        info = {}
        return self.state, reward, done, info
    
    def reset(self):
#         if self.exploring_starts:
#             while self.state == self.goal:
#                 self.state = tuple(self.observation_space.sample())
#         else:
#             self.state = (0, 0)
        self.state = (0,0)
        return self.state

    
    def get_next_state(self,state,action):
        if action == 0:
            next_state = (state[0] - 1, state[1])
        elif action == 3:                                   
            next_state = (state[0], state[1] + 1)
        elif action == 1:
            next_state = (state[0] + 1, state[1])
        elif action == 2:
            next_state = (state[0], state[1] - 1)
        else:
            raise ValueError("Action value not supported:", action)
        if next_state in self.maze[state]:
            return next_state
        return state
    
    def compute_reward(self,state,action):
        next_state = self.get_next_state(state, action)
        if next_state == self.goal:
            return 1
#             return - (self.distances[next_state] / self.distances.max())
        return -1 
#     float(state != self.goal)

    def cal_distances(self,goal,maze,size):
        distances = np.full((size,size),np.inf)
        visited = set()
        distances[goal] = 0.0

        while visited != set(maze):
            sorted_distance = [(i // size, i % size) for i in distances.argsort(axis=None)] 
            closest = next(x for x in sorted_distance if x not in visited)
            visited.add(closest)

            for neighbour in maze[closest]:
                distances[neighbour] = min(distances[neighbour], distances[closest] + 1)
        return distances
    
    def create_maze(self,size):
        maze = {(row,col) : [(row-1,col),(row+1,col),(row,col-1),(row,col+1)] for row in range(size) for col in range(size)}
        left_edges = [[(row,0),(row,-1)] for row in range(size)]
        right_edges = [[(row,size-1),(row,size)] for row in range(size)]
        upper_edges = [[(0,col),(-1,col)] for col in range(size)]
        lower_edges = [[(size-1,col),(size,col)] for col in range(size)]
        
        walls = [[(0,0),(1,0)],[(0,2),(0,3)],[(0,7),(0,8)],[(0,4),(1,4)],[(0,5),(1,5)],[(0,6),(1,6)],
             [(1,5),(1,6)],[(1,6),(1,7)],[(1,8),(1,9)],[(1,1),(1,2)],[(1,3),(1,4)],[(1,1),(2,1)],
             [(1,2),(2,2)],[(1,7),(2,7)],[(1,8),(2,8)],[(2,8),(2,9)],[(2,7),(3,7)],
             [(2,6),(3,6)],[(2,5),(2,6)],[(2,4),(2,5)],[(2,3),(2,4)],[(2,3),(3,3)],
             [(2,2),(2,3)],[(2,0),(2,1)],[(3,0),(3,1)],[(3,1),(3,2)],[(4,1),(4,2)],
             [(4,1),(5,1)],[(3,2),(4,2)],[(3,3),(4,3)],[(3,4),(4,4)],[(3,5),(4,5)],
             [(3,4),(3,5)],[(3,7),(3,8)],[(3,8),(4,8)],[(3,9),(4,9)],[(5,0),(5,1)],[(6,0),(6,1)],
             [(7,0),(7,1)],[(8,0),(9,0)],[(5,1),(5,2)],[(6,1),(6,2)],[(7,1),(7,2)],[(8,1),(8,2)],
             [(5,2),(5,3)],[(6,2),(6,3)],[(7,2),(8,2)],[(8,2),(9,2)],[(8,3),(9,3)],[(7,3),(8,3)],
             [(6,3),(7,3)],[(4,3),(5,3)],[(5,4),(6,4)],[(5,4),(5,5)],[(4,4),(5,4)],
             [(4,5),(4,6)],[(4,6),(4,7)],[(4,6),(5,6)],[(4,7),(5,7)],[(4,8),(5,8)],[(5,5),(6,5)],
             [(5,6),(6,6)],[(5,6),(5,7)],[(5,8),(5,9)],[(6,7),(7,7)],[(6,8),(7,8)],
             [(6,9),(7,9)],[(7,6),(7,7)],[(6,7),(6,8)],[(7,7),(8,7)],[(7,8),(8,8)],
             [(9,7),(9,8)],[(8,6),(9,6)],[(8,5),(9,5)],[(7,4),(8,4)],[(7,4),(7,5)],[(8,4),(8,5)],
             [(8,6),(8,7)],[(8,8),(8,9)]]
        obstacles = left_edges+right_edges+upper_edges+lower_edges+walls
        
        for src, dst in obstacles:
            maze[src].remove(dst)

            if dst in maze:
                maze[dst].remove(src)
        return maze
    
    def rendar(self,mode):
        assert mode in ['human','rbg_array']

        screen_size = 600
        scale = screen_size / 10

        if self.screen is None:
            pygame.init()
            self.screen = pygame.Surface((screen_size, screen_size))

        surf = pygame.Surface((screen_size, screen_size))
        surf.fill((22, 36, 71))


        for row in range(10):
            for col in range(10):

                state = (row, col)
                for next_state in [(row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)]:
                    if next_state not in self.maze[state]:

                        # Add the geometry of the edges and walls (i.e. the boundaries between
                        # adjacent squares that are not connected).
                        row_diff, col_diff = np.subtract(next_state, state)
                        left = (col + (col_diff > 0)) * scale - 2 * (col_diff != 0)
                        right = ((col + 1) - (col_diff < 0)) * scale + 2 * (col_diff != 0)
                        top = (10 - (row + (row_diff > 0))) * scale - 2 * (row_diff != 0)
                        bottom = (10 - ((row + 1) - (row_diff < 0))) * scale + 2 * (row_diff != 0)

                        gfxdraw.filled_polygon(surf, [(left, bottom), (left, top), (right, top), (right, bottom)], (255, 255, 255))

        # Add the geometry of the goal square to the viewer.
        left, right, top, bottom = scale * 4 + 10, scale * 5 - 10, scale - 10, 10
        gfxdraw.filled_polygon(surf, [(left, bottom), (left, top), (right, top), (right, bottom)], (40, 199, 172))

        # Add the geometry of the agent to the viewer.
        agent_row = int(screen_size - scale * (self.state[0] + .5))
        agent_col = int(scale * (self.state[1] + .5))
        gfxdraw.filled_circle(surf, agent_col, agent_row, int(scale * .6 / 2), (228, 63, 90))

        surf = pygame.transform.flip(surf, False, True)
        self.screen.blit(surf, (0, 0))

        return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2))
        
