import numpy as np
import pygame
from pytorch_mlp import MLPRegression
import argparse
from console import FlappyBirdEnv
from random import random, choice, sample, choices
from collections import deque
import pickle
import os
from math import ceil

STUDENT_ID = 'a1646969'
DEGREE = 'PG'


class MyAgent:
    def __init__(self, show_screen=False, load_model_path=None, mode=None, storage_path=None):
        # do not modify these
        self.show_screen = show_screen
        if mode is None:
            self.mode = 'train'
        else:
            self.mode = mode

        self.storage = deque(maxlen=10000)
        
        if self.mode == 'train':
            if storage_path and os.path.exists(storage_path):
                with open(storage_path, 'rb') as f:
                    self.storage = pickle.load(f)
                print(f"Loaded storage from {storage_path}, length: {len(self.storage)}")
            else:
                print("No storage exists. Initialised new storage que.")

        
        self.network = MLPRegression(input_dim=4, output_dim=2, learning_rate=0.001)
        self.network2 = MLPRegression(input_dim=4, output_dim=2, learning_rate=0.001)
        MyAgent.update_network_model(net_to_update=self.network2, net_as_source=self.network)

        self.epsilon = 1.0 # probability ε in Algorithm 2
        self.epsilon_decay = 0.995
        self.min_epsilon = 0.05
        self.n = 32  # the number of samples you'd want to draw from the storage each time
        self.discount_factor = 0.95  # γ in Algorithm 2

        self.prev_score = 0
        self.last_action = 1

        # do not modify this
        if load_model_path:
            self.load_model(load_model_path)
            print()
            print("Succesfully loaded the existing model!")
        else:
            print()
            print("Generated a new model.")

    def choose_action(self, state: dict, action_table: dict) -> int:
        """
        This function should be called when the agent action is requested.
        Args:
            state: input state representation (the state dictionary from the game environment)
            action_table: the action code dictionary
        Returns:
            action: the action code as specified by the action_table
        """
        game_state = state
        actions = [action_table['jump'], action_table['do_nothing']]
        my_state = self.build_state(game_state) # phi_t

        random_number = random()
        epsilon = self.epsilon

        if self.mode == 'train':
            
            if random_number < epsilon:
                my_action = choice(actions)
            else:
                my_action = self.get_best_action(my_state, actions)
            self.storage.append([my_state, my_action, None, None])
            self.last_action = my_action
        else:
            my_action = self.get_best_action(my_state, actions)
            self.last_action = my_action
        return my_action

    def receive_after_action_observation(self, state: dict, action_table: dict) -> None:
        """
        This function should be called to notify the agent of the post-action observation.
        Args:
            state: post-action state representation (the state dictionary from the game environment)
            action_table: the action code dictionary
        Returns:
            None
        """
        game_next_state = state
        actions = [action_table['jump'], action_table['do_nothing']]

        if self.mode == 'train':
            
            is_score_increased = False
            if game_next_state['score'] > self.prev_score:
                is_score_increased = True

            my_next_state = self.build_state(game_next_state)
            reward = self.get_reward(game_next_state, my_next_state, is_score_increased, self.last_action)
            
            if game_next_state['done'] == True:
                next_q_value = 0

            else:
                next_q_list = []
                for action in actions:
                    input_vector = np.array([my_next_state])
                    q_output = self.network2.predict(input_vector)
                    q_candidate = q_output[0][action]
                    next_q_list.append(q_candidate)
                next_q_value = max(next_q_list)

            self.storage[-1][2] = reward
            self.storage[-1][3] = next_q_value

            X, Y, W = [], [], []

            if len(self.storage) < self.n:
                return

            mini_batch = sample(self.storage, self.n)
            for transition in mini_batch:
            
                my_state, my_action, reward, next_q_value = transition
                
                x = my_state
        
                y_scalar = float(reward + (self.discount_factor * next_q_value))
                y = [0.0, 0.0]
                y[my_action] = y_scalar
                
                w = self.one_hot(my_action)

                X.append(x)
                Y.append(y)
                W.append(w)
            
            self.network.fit_step(X, Y, W)
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.min_epsilon)

    def save_model(self, path: str = 'my_model.ckpt'):
        """
        Save the MLP model. Unless you decide to implement the MLP model yourself, do not modify this function.

        Args:
            path: the full path to save the model weights, ending with the file name and extension

        Returns:

        """
        self.network.save_model(path=path)

    def load_model(self, path: str = 'my_model.ckpt'):
        """
        Load the MLP model weights.  Unless you decide to implement the MLP model yourself, do not modify this function.
        Args:
            path: the full path to load the model weights, ending with the file name and extension

        Returns:

        """
        self.network.load_model(path=path)

    @staticmethod
    def update_network_model(net_to_update: MLPRegression, net_as_source: MLPRegression):
        """
        Update one MLP model's model parameter by the parameter of another MLP model.
        Args:
            net_to_update: the MLP to be updated
            net_as_source: the MLP to supply the model parameters

        Returns:
            None
        """
        net_to_update.load_state_dict(net_as_source.state_dict())

    def build_state(self, state: dict) -> list:
    
        if len(state['pipes']) != 0:
            pipe = state['pipes'][0]
            pipe_x = pipe['x']
            pipe_y_top = pipe['top']
            pipe_y_bottom = pipe['bottom']
            window_center_y = (pipe_y_top + pipe_y_bottom) / 2

        # bird information
        bird_x = state['bird_x']
        bird_y = state['bird_y']
        bird_velocity = state['bird_velocity']

        # screen information       
        screen_width = state['screen_width']
        screen_height = state['screen_height']

        # state estabilisation
        
        if len(state['pipes']) == 0:
            window_y_distance = pipe_x_distance = 0
    
        else:
            window_y_distance = (window_center_y - bird_y) / screen_height
            pipe_x_distance = (pipe_x - bird_x) / screen_width
        
        fall_distance = bird_y / screen_height
        fall_speed = bird_velocity / 10

        return [window_y_distance, pipe_x_distance, fall_distance, fall_speed]

    def one_hot(self, action_number: int) -> list:
        """
        action_table:
            jump: 0 # make the birdie jump
            do_nothing: 1 # literally do nothing (let the gravity do the work!)
            quit_game: 2 # this allows the agent to close the game window, useful for the human agent, AI agent should ignore this.
        """
        onehot_action = [0] * 2
        onehot_action[action_number] = 1

        return onehot_action

    def get_best_action(self, state_vector: list, actions: list) -> int:
        q_values = []

        for action in actions:
            input_vector = np.array([state_vector])
            q_output = self.network.predict(input_vector)
            q_value = q_output[0][action]
            q_values.append(q_value)
        
        max_q_idx = np.argmax(q_values)
        best_action = actions[max_q_idx]
        
        return best_action

    def get_reward(self, game_state: dict, my_state: list, is_score_increased=False, action=None) -> float:
        
        game_next_state = game_state
        my_next_state = my_state

        if game_next_state['done']:
            if game_next_state['done_type'] == 'well_done':
                return 200
            else:
                return -1000

        window_y_distance, pipe_x_distance, fall_distance, fall_speed = my_next_state
        
        reward = 1.0

        '''Reward for mileage'''
        reward += 0.002 * game_next_state['mileage']

        '''Reward for distance from window center'''
        reward += (1 - abs(window_y_distance)) * 5.0

        '''Reward for distance from pipe regarding window center'''
        if pipe_x_distance < 0.2:
            if abs(window_y_distance) < 0.3:
                reward += 3.0
            else:
                reward -= 4.0

        '''Reward for keep flying in the middle of screen'''
        if 0.35 <= fall_distance <= 0.65:
            reward += 2.5
        elif 0.2 <= fall_distance < 0.35 or 0.65 < fall_distance <= 0.8:
            reward += 1.0
        else:
            reward -= 2.5 
        
        '''Reward for proper action'''
        if action == 0:  #jump
            if fall_distance < 0.2:
                reward -= 4.0
            elif fall_distance < 0.5:
                reward -= 1.0
            else:
                reward += 0.5
        elif action == 1:  # do_nothing
            if 0.35 <= fall_distance <= 0.65:
                reward += 1.5
            elif 0.2 <= fall_distance < 0.35 or 0.65 < fall_distance <= 0.8:
                reward += 0.5
            else:
                reward -= 2.0

        '''Additional Penalty for position polarisation'''
        if fall_distance < 0.1:
            reward -= 6.0
        elif fall_distance > 0.9:
            reward -= 4.0

        '''Penalty for flying speed'''
        reward -= abs(fall_speed) * 0.3

        '''Reward for increasing score'''
        if is_score_increased:
            reward += game_next_state['score'] ** 1.5 
    
        return reward

def get_train_level(episode: int, episodes: int) -> int:
    
    episode_ratio = episode / episodes

    if episode_ratio < 0.1: 
        level = 1
            
    elif episode_ratio < 0.3: 
        level = choices([1, 2], weights=[0.2, 0.8])[0] 

    elif episode_ratio < 0.5: 
        level = choices([2, 3], weights=[0.3, 0.7])[0] 
        
    elif episode_ratio < 0.7: 
        level = choices([2, 3, 5], weights=[0.2, 0.3, 0.5])[0] 
    
    else:
        level = choices([2, 3, 5, 6], weights=[0.05, 0.2, 0.25, 0.6])[0]

    return level

def get_finetune_level() -> int:
    weights = [0.3, 2, 2, 2.5, 1.5]
    normalized_weights = [w / sum(weights) for w in weights]
    level = choices([1, 2, 3, 5, 6], weights=normalized_weights)[0]
    return level

def eval(env_dict: dict) -> int:
    
    assessment_mark = 0
    eval_agent = MyAgent(show_screen=False, load_model_path='my_model.ckpt', mode='eval')

    print("\nevaluation result:")

    for level in [1, 2, 3, 5, 6]: 
        
        eval_env = env_dict[level]
        episodes = 10
        scores = list()
        
        for episode in range(episodes):
            eval_env.play(player=eval_agent)
            scores.append(eval_env.score)
        
        max_score = np.max(scores)
        mean_score = np.mean(scores)
        
        print(f"level {level}: max={max_score}, mean={mean_score}")
        
        if (level == 1 and mean_score == 10):
            assessment_mark += 8
        elif (level == 2 and mean_score >= 5):
            assessment_mark += 7
        elif (level == 3 and max_score >= 5):
            assessment_mark += 6
        elif (level == 5 and max_score >= 5):
            assessment_mark += 6
        elif (level == 6):
            assessment_mark += min(ceil(((max_score - 1) / 10) * 3), 3)
    
    print(f"final mark: {assessment_mark}")

    return assessment_mark

def update_score(score: int, score_board: dict) -> None:

    if score == 0:
        score_board['0'] += 1
        
    elif 1 <= score <= 4:
        score_board['1-4'] += 1
        
    elif 5 <= score <= 7:
        score_board['5-7'] += 1

    elif 8 <= score <= 9:
        score_board['8-9'] += 1
        
    elif score == 10:
        score_board['10'] += 1

def score_goal_check(level: int, score: int) -> bool:
    
    if (level == 1 and score == 10) or \
        (level == 2 and score >= 8) or \
        (level in [3, 5] and score >= 5) or \
        (level == 6 and score >= 5):
        return True
    else:
        return False
    
def show_score_board(episode: int, episodes: int, score_board: dict, level_board: dict, phase: int=1, accumulated: int=0) -> None:
    if (episode + 1) % 100 == 0:
        print(f"\n{episode + 1} / {phase * episodes} are completed.") 
        for key in score_board.keys():
            print(f"{key} score ratio: {(score_board[key] / (accumulated + episode)) * 100:.2f} %")
        for key in level_board.keys():
            print(f"{key} level count: {level_board[key]}")

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--target_mark', type=int, default=30)

    args = parser.parse_args()

    if args.mode == 'train':

        is_finished = False

        env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) 
                    for level in [1, 2, 3, 5, 6]}

        agent = MyAgent(show_screen=False)

        episodes = 10000

        target_mark = args.target_mark

        score_board = {'0': 0, '1-4': 0, '5-7': 0, '8-9': 0, '10': 0}
        level_board = {1: 0, 2: 0, 3: 0, 5: 0, 6: 0}

        print(f"\n{episodes} episodes")
        print(f"epsilon: {agent.epsilon}")
        print(f"epsilon decay: {agent.epsilon_decay}")
        print(f"discount factor: {agent.discount_factor}")
        print(f"target mark: {target_mark}")

        for phase in [1, 2]:

            accumulated = 0 if phase == 1 else 10000

            print(f"\ntraining phase {phase} starts...")

            for episode in range(episodes):

                level = get_train_level(episode, episodes) if phase == 1 else get_finetune_level()

                env = env_dict[level]
                env.play(player=agent)
                level_board[level]+= 1
                score = env.score
                agent.prev_score = score    
                
                update_score(score, score_board)
                show_score_board(episode, episodes, score_board, level_board, phase, accumulated)
                
                if score_goal_check(level, score) or random() < 0.05:
                    

                    if phase == 1:                    

                        MyAgent.update_network_model(agent.network2, agent.network)
                        agent.save_model(path='my_model.ckpt')
                        with open('my_storage.pkl', 'wb') as f:
                            pickle.dump(agent.storage, f)

                
                    if phase == 2:
                        
                        MyAgent.update_network_model(agent.network2, agent.network)
                        agent.save_model(path='my_model.ckpt')
                        with open('my_storage.pkl', 'wb') as f:
                            pickle.dump(agent.storage, f)
                        eval_env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) for level in [1, 2, 3, 5, 6]}
                        
                        eval_mark = eval(eval_env_dict)
                        
                        if eval_mark >= target_mark:
                            print(f"\nmodel mark is larger than {target_mark}. Finishing training.")
                            is_finished = True
                            break

            if is_finished == True:
                break

        if is_finished == False:
            eval_env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) for level in [1, 2, 3, 5, 6]}
            eval_mark = eval(eval_env_dict)
            print(f"\nTraining is finished with final mark {eval_mark}.")

    elif args.mode == 'finetune':
        
        is_finished = False

        env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) 
                    for level in [1, 2, 3, 5, 6]}

        agent = MyAgent(show_screen=False, load_model_path='my_model.ckpt', storage_path='my_storage.pkl')
        
        episodes = 10000
        
        target_mark = args.target_mark

        agent.epsilon = 0.1

        score_board = {'0': 0, '1-4': 0, '5-7': 0, '8-9': 0, '10': 0}
        level_board = {1: 0, 2: 0, 3: 0, 5: 0, 6: 0}

        print(f"\n{episodes} episodes")
        print(f"epsilon: {agent.epsilon}")
        print(f"epsilon decay: {agent.epsilon_decay}")
        print(f"discount factor: {agent.discount_factor}")
        print(f"target mark: {target_mark}")

        print(f"\nadditional fine-tuning training starts...")

        for episode in range(episodes):

            level = get_finetune_level()
            env = env_dict[level]
            env.play(player=agent)
            level_board[level]+= 1
            score = env.score
            agent.prev_score = score

            update_score(score, score_board)
            show_score_board(episode, episodes, score_board, level_board)
                    
            if score_goal_check(level, score) or random() < 0.05:
            
                MyAgent.update_network_model(agent.network2, agent.network)

                agent.save_model(path='my_model.ckpt')
                with open('my_storage.pkl', 'wb') as f:
                    pickle.dump(agent.storage, f)

                eval_env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) for level in [1, 2, 3, 5, 6]}
                eval_mark = eval(eval_env_dict)

                if eval_mark >= target_mark:
                    print(f"\nmodel mark is larger than {target_mark}. Finishing training.")
                    is_finished = True
                    break

        if is_finished == False:
            eval_env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) for level in [1, 2, 3, 5, 6]}
            eval_mark = eval(eval_env_dict)
            print(f"\nTraining is finished with final mark {eval_mark}.")
    
    elif args.mode == 'my_eval':
        
        eval_env_dict = {level: FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=level, game_length=10) for level in [1, 2, 3, 5, 6]}

        eval_mark = eval(eval_env_dict)
        print(f"\nTraining is finished with final mark {eval_mark}.")

    elif args.mode == 'eval':

        env2 = FlappyBirdEnv(config_file_path='config.yml', show_screen=False, level=args.level)
        agent2 = MyAgent(show_screen=False, load_model_path='my_model.ckpt', mode='eval')

        episodes = 10
        scores = list()
        for episode in range(episodes):
            env2.play(player=agent2)
            scores.append(env2.score)

        print(np.max(scores))
        print(np.mean(scores))
