# 간단한 강화학습
![image](https://user-images.githubusercontent.com/16199830/158932662-ebf48e23-0b55-4346-9011-a64274f14081.png)
1. 우선 게임은 게이머에게 현재의 상태를 보여줍니다. 캐릭터는 어디에 있고, 장애물은 어디에 있는지 알려줍니다.
1. 동시에 현재의 점수도 알려줍니다. 게이머는 이 값이 높아지는 것이 상이고, 장애물에 부딪히는 것이 벌입니다.
1. 관찰의 결과에 따라서 어떤 상태에서 어떻게 행동해야 더 많은 상을 받고, 더 적은 벌을 받을 수 있는지를 알게 됩니다.
1. 즉, 판단력이 강화된 것입니다.
1. 판단에 따라서 행동을 합니다.
1. 그 행동은 게임에 변화를 주게 됩니다.  
  
[Reference](https://opentutorials.org/course/4548/28949)

# Keras와 Gym을 활용한 예시
[Github](https://github.com/KerasKorea/KEKOxTutorial/blob/master/134_Keras%20%EC%99%80%20Gym%20%EA%B3%BC%20%ED%95%A8%EA%BB%98%ED%95%98%EB%8A%94%20Deep%20Q-Learning%20%EC%9D%84%20%ED%96%A5%ED%95%9C%20%EC%97%AC%ED%96%89.md)

```
class CartPole:
    def __init__(self):
        self.sample_batch_size = 32
        self.episodes          = 10000
        self.env               = gym.make('CartPole-v1')

        self.state_size        = self.env.observation_space.shape[0]
        self.action_size       = self.env.action_space.n
        self.agent             = Agent(self.state_size, self.action_size)


    def run(self):
        try:
            for index_episode in range(self.episodes):
                state = self.env.reset()
                state = np.reshape(state, [1, self.state_size])

                done = False
                index = 0
                while not done:
#                    self.env.render()

                    action = self.agent.act(state)

                    next_state, reward, done, _ = self.env.step(action)
                    next_state = np.reshape(next_state, [1, self.state_size])
                    self.agent.remember(state, action, reward, next_state, done)
                    state = next_state
                    index += 1
                print("Episode {}# Score: {}".format(index_episode, index + 1))
                self.agent.replay(self.sample_batch_size)
        finally:
            self.agent.save_model()
```

# DQN for Multi-agent RL
[Github](https://github.com/mohammadasghari/dqn-multi-agent-rl)

해당 예시 같은 경우에는 predators and prey 케이스를 pygame 라이브러리를 사용하여 구현하였으므로 큰 도움이 될 것으로 보인다.

```
...
for xrange():
    all_agents.append(Agent(state_size, action_space, b_idx, brain_file, args))

env.run(all_agents, rewards_file, timesteps_file)
```

# Research framework for distributed multi-agent RL
[Github](https://github.com/instadeepai/Mava)
[Quickstart](https://github.com/instadeepai/Mava/blob/develop/examples/tf/quickstart.ipynb)

# Unity ml-agent
unity로 만든 환경에서 에이전트들에게 머신러닝 돌릴 수 있는 프레임워크를 제공해주는듯 
[git-hub](https://github.com/Unity-Technologies/ml-agents)

mlagent 예시 비디오
[Unity ML-agents 예제 ](https://youtu.be/_9aPZH6pyA8)
