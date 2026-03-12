"""
2D Grid World Reinforcement Learning with Q-learning.

Agent "o" moves in a 2D grid to find the treasure "T".
"""

import numpy as np
import pandas as pd
import time

np.random.seed(2)

HEIGHT = 4
WIDTH = 6
N_STATES = HEIGHT * WIDTH

ACTIONS = ["up", "down", "left", "right"]

EPSILON = 0.9
ALPHA = 0.1
GAMMA = 0.9
MAX_EPISODES = 20
FRESH_TIME = 0.1

TREASURE = (HEIGHT - 1, WIDTH - 1)


def state_to_pos(state):
    return divmod(state, WIDTH)


def pos_to_state(pos):
    return pos[0] * WIDTH + pos[1]


def build_q_table(n_states, actions):
    return pd.DataFrame(np.zeros((n_states, len(actions))), columns=actions)


def choose_action(state, q_table):
    state_actions = q_table.iloc[state, :]
    if (np.random.uniform() > EPSILON) or ((state_actions == 0).all()):
        action = np.random.choice(ACTIONS)
    else:
        action = state_actions.idxmax()
    return action


def get_env_feedback(S, A):

    r, c = state_to_pos(S)

    if A == "up":
        r = max(r - 1, 0)
    elif A == "down":
        r = min(r + 1, HEIGHT - 1)
    elif A == "left":
        c = max(c - 1, 0)
    elif A == "right":
        c = min(c + 1, WIDTH - 1)

    if (r, c) == TREASURE:
        return "terminal", 1
    else:
        return pos_to_state((r, c)), 0


def clear_screen():
    print("\033[H\033[J", end="")


def update_env(S, episode, step_counter):
    clear_screen()

    grid = [["-" for _ in range(WIDTH)] for _ in range(HEIGHT)]

    tr, tc = TREASURE
    grid[tr][tc] = "T"

    if S == "terminal":
        print(f"Episode {episode + 1}: total_steps = {step_counter}")
        time.sleep(2)
    else:
        r, c = state_to_pos(S)
        grid[r][c] = "o"

        for row in grid:
            print(" ".join(row))

        print(f"\nEpisode: {episode + 1}  Steps: {step_counter}")
        time.sleep(FRESH_TIME)


def rl():

    q_table = build_q_table(N_STATES, ACTIONS)

    for episode in range(MAX_EPISODES):
        step_counter = 0
        S = pos_to_state((0, 0))
        is_terminated = False

        update_env(S, episode, step_counter)

        while not is_terminated:
            A = choose_action(S, q_table)
            S_, R = get_env_feedback(S, A)

            q_predict = q_table.loc[S, A]

            if S_ != "terminal":
                q_target = R + GAMMA * q_table.iloc[S_, :].max()
            else:
                q_target = R
                is_terminated = True

            q_table.loc[S, A] += ALPHA * (q_target - q_predict)

            S = S_
            step_counter += 1

            update_env(S, episode, step_counter)

    return q_table


if __name__ == "__main__":
    q_table = rl()
    print("\nQ-table:\n")
    print(q_table)
