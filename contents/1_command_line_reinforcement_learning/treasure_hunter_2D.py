"""
2D Grid World Reinforcement Learning with Q-learning.

Agent "o" moves in a 2D grid to find the treasure "T".

Reinforcement Learning (RL) idea:
- An agent learns by trial and error.
- It takes actions, gets rewards, and improves over time.
- Goal: learn the best actions to reach the treasure efficiently.
"""

import numpy as np
import pandas as pd
import time

# Fix randomness so results are reproducible
np.random.seed(2)

# Grid size (4 rows x 6 columns)
HEIGHT = 4
WIDTH = 6

# Total number of states (each cell is a state)
N_STATES = HEIGHT * WIDTH

# Possible actions the agent can take
ACTIONS = ["up", "down", "left", "right"]

# RL Hyperparameters (control learning behavior)
EPSILON = 0.9  # Probability of choosing BEST known action (vs random)
ALPHA = 0.1  # Learning rate (how fast we update knowledge)
GAMMA = 0.9  # Discount factor (importance of future rewards)
MAX_EPISODES = 20  # How many times the agent plays the game
FRESH_TIME = 0.1  # Delay for visualization

# Treasure location (bottom-right corner)
TREASURE = (HEIGHT - 1, WIDTH - 1)


def state_to_pos(state):
    """
    Convert a state index (0 → 23) into (row, col).
    Example: state 7 → (1, 1)
    """
    return divmod(state, WIDTH)


def pos_to_state(pos):
    """
    Convert (row, col) into a single state number.
    Example: (1, 1) → 7
    """
    return pos[0] * WIDTH + pos[1]


def build_q_table(n_states, actions):
    """
    Create the Q-table.

    Q-table:
    - Rows = states
    - Columns = actions
    - Values = how good each action is in that state

    Initially all values are 0 (agent knows nothing).
    """
    return pd.DataFrame(np.zeros((n_states, len(actions))), columns=actions)


def choose_action(state, q_table):
    """
    Decide what action to take.

    Strategy: ε-greedy
    - With probability EPSILON → choose best known action
    - Otherwise → explore (random action)

    This balances:
    - Exploration (try new things)
    - Exploitation (use what we learned)
    """
    state_actions = q_table.iloc[state, :]

    # If random OR all values are zero (no knowledge yet)
    if (np.random.uniform() > EPSILON) or ((state_actions == 0).all()):
        action = np.random.choice(ACTIONS)  # explore
    else:
        action = state_actions.idxmax()  # exploit best action

    return action


def get_env_feedback(S, A):
    """
    Environment response:
    Given current state (S) and action (A),
    return:
    - next state (S_)
    - reward (R)

    Reward:
    - +1 if reach treasure
    - 0 otherwise
    """

    r, c = state_to_pos(S)

    # Move agent based on action (stay within boundaries)
    if A == "up":
        r = max(r - 1, 0)
    elif A == "down":
        r = min(r + 1, HEIGHT - 1)
    elif A == "left":
        c = max(c - 1, 0)
    elif A == "right":
        c = min(c + 1, WIDTH - 1)

    # Check if treasure reached
    if (r, c) == TREASURE:
        return "terminal", 1  # end of episode
    else:
        return pos_to_state((r, c)), 0  # continue


def clear_screen():
    """Clear terminal screen (for animation effect)."""
    print("\033[H\033[J", end="")


def update_env(S, episode, step_counter):
    """
    Visualize the grid:
    - "o" = agent
    - "T" = treasure
    - "-" = empty space
    """
    clear_screen()

    # Create empty grid
    grid = [["-" for _ in range(WIDTH)] for _ in range(HEIGHT)]

    # Place treasure
    tr, tc = TREASURE
    grid[tr][tc] = "T"

    if S == "terminal":
        # Episode finished
        print(f"Episode {episode + 1}: total_steps = {step_counter}")
        time.sleep(2)
    else:
        # Place agent
        r, c = state_to_pos(S)
        grid[r][c] = "o"

        # Print grid
        for row in grid:
            print(" ".join(row))

        print(f"\nEpisode: {episode + 1}  Steps: {step_counter}")
        time.sleep(FRESH_TIME)


def rl():
    """
    Main Reinforcement Learning loop.

    Q-learning formula:
    Q(s, a) ← Q(s, a) + α * (target - prediction)

    where:
    - prediction = current Q value
    - target = reward + future reward estimate
    """

    # Initialize Q-table
    q_table = build_q_table(N_STATES, ACTIONS)

    # Run multiple episodes (games)
    for episode in range(MAX_EPISODES):
        step_counter = 0

        # Start position (top-left corner)
        S = pos_to_state((0, 0))
        is_terminated = False

        update_env(S, episode, step_counter)

        while not is_terminated:
            # Step 1: choose action
            A = choose_action(S, q_table)

            # Step 2: take action → get next state and reward
            S_, R = get_env_feedback(S, A)

            # Step 3: current estimate (prediction)
            q_predict = q_table.loc[S, A]

            # Step 4: compute target
            if S_ != "terminal":
                # future reward included
                q_target = R + GAMMA * q_table.iloc[S_, :].max()
            else:
                # no future if terminal
                q_target = R
                is_terminated = True

            # Step 5: update Q-value
            q_table.loc[S, A] += ALPHA * (q_target - q_predict)

            # Move to next state
            S = S_
            step_counter += 1

            # Update visualization
            update_env(S, episode, step_counter)

    return q_table


if __name__ == "__main__":
    # Train the agent
    q_table = rl()

    # Show learned knowledge
    print("\nQ-table:\n")
    print(q_table)
