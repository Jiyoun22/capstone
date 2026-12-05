<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/33966a4e-def9-46b0-872c-009795a33a62" /># Capstone
한국어 소개 글이 아래에 나와있습니다.

The Korean introduction is above, and the English introduction follows below.

# 프로젝트 소개
### 프로젝트 제목 
임베딩 기반 DB를 활용한 인터랙티브 동화 Q&A 및 독후감 평가 서비스 구축을 위한 LLM 모델 비교 및 최적 모델 선정 연구

### 프로젝트 요약 
 일반적인 동화를 기반으로 사후의 독후 감사, 혹은 내용 정리를 맞춤형으로 진행하는 서비스를 제안한다. 본래의 동화를 사용하여 기존 동화 창작자의 의도를 무너트리지 않고, 동화를 읽은 후에는 사용자 맞춤형 독후 감상을 진행한다는 점에서 주목할 수 있다. 현 시스템에서는 책을 읽으면서 궁금한 내용을 바로 질문할 수 있도록 LL을 연동하였다. 이 기능을 통해 동화를 읽으면서 오프라인 환경에서도 LLM을 통한 질의응답이 가능하다. 여러 질문을 통해 사용자가 느낀 점을 데이터베이스로 만들고, LLM을 통해 사용자가 쓴 글을 '집중력', '표현력', '창의성' 3가지로 평가할 수 있다는 점에서 교육적인 독서 프로그램으로 발전할 수 있다.

# 서론
 본 연구에서는 기존의 인터렉티브 동화와는 달리, 동화를 읽는 동안 사용자와 동화 간의 상호작용이 가능하고, 동화를 읽은 후에는 사용자가 독후감 작성하는 기능이 있다. 사용자가 쓴 글을 LLM을 통해 분석하여 집중력, 표현력, 창의성 등을 평가할 수 있는 인터렉테브 동화 시스템이다.
  오프라인에서도 궁금증을 해결할 수 있는 환경을 제공하기 위하여, LM Studio를 사용하였다. LM Studio에서 제공하는 모델 중 적절한 모델을 찾아서 적용한다. 본 서비스는 Windonws Server 환경에서 Visual Studio Code(VSCode)를 사용한다. 서비스 개발에 Python, Java, JavaScript, HTML/CSS를 사용하고, Flask를 사용하여 서버를 구축하였으며, 데이터베이스는 MySQL로 데이터를 저장 및 관리한다. 제작 환경은 GPU를 사용하지 않고, 실행이 가능한 환경에서 구현하였다.

# 본론
<img width="1737" height="790" alt="본론" src="https://github.com/user-attachments/assets/a722cbf5-dbe1-49de-a768-c0c0d62da654" />

 
 이 서비스는 '동화 읽기'와 '독후 활동'으로 나뉜다. 먼저, '동화 읽기'에서 사용자는 각 동화 페이지마다 내장된 동화 MP3를 들으면서 동화를 읽을 수 있다. 궁금한 점이 있으면 바로 음성이나 텍스트로 궁금한 내용을 LLM으로 질문할 수 있다. 질문에 대한 대답도 음성 답변을 통해 출력된다. 다음으로, 동화를 읽은 후에는 '독후 활동'이 가능하다. 아동 사용자는 동화를 읽은 후에 읽은 동화에 대해 내장된 질문의 답을 하거나 부모 사용자가 입력한 질문에 대한 답을 적는다. 이후 작성한 감상문에 대해 LLM이 평가 항목에 따라 평가를 한 후, 평가내용을 사용자가 볼 수 있다. 평가 유형별 질문은 다음과 같다.
 
| 질문번호 | 평가유형 | 질문 |
|---|---|---|
|1| 표현력 | 동화 속 인물에게 해주고 싶은 말을 적어보세요. |
|2| 창의력 | 내가 만약 '동화 제목' 동화 속에 들어가게 된다면, 이야기가 어떻게 진행될지 상상해보세요. |
|3-1| 집중력 | '동화 제목' 동화를 읽고 느낀 점이 무엇인가요? |
|3-2| 집중력 | 사용자 입력 질문|

 질의응답을 사용하면 LLM에 입력한 질문과 그의 답변이 DB에 저장되기 때문에. 이전에 입력된 질문에 대해 답변을 빠르게 제공할 수 있다. 예를 들어, '잔디가 뭐야?'와 '진디가 뭘까요?'와 같이 표현이 다르지만 유사한 의미를 전달하는 질문에 대해 효율적인 대응을 할 수 있다.
 사용자가 동화를 읽으면서 LLM과의 질의응답을 진행했는지에 따라 질문이 달라진다. 질의응답을 진행하였다면질의응답 시에 사용자가 시스템에 입력한 질문(3-2)이 3번에 그대로 출력된다. 만약 진행하지 않았다면, 내장된 질문(3-1)이 출력된다. LLM의 대답과 유사하게 답변할수록 높은 집중력 점수로 채점된다. 이러한 유사도 평가는 코사인 유사도(Cosine Similarity)를 이용한다.

 해당 프로젝트에 사용되는 LLM을 선정하기 위하여 두 가지 실험을 진행하였다. 첫번째로는 동화를 읽으면서 질문을 하였을 때, 적절한 대답을 하는 지를 평가하였다. 아래의 네 가지 평가 기준에 따라 선정하였다. 
 
| 질문번호 | 모델 평가 기준 |
|---|---|
|1| 결과값 출력까지 걸리는 시간 |
|2| LLM이 동화 내용에 기반한 적절한 답변을 했는가? |
|3| LLM의 평가는 모든 답변에 일관적인가? |
|4| 아이들이 사용하기에 적절한 말투를 사용하는가? |

첫 번째 실험으로 네 가지의 모델 ‘OpenHermes-2.5-Mistral-7B’,‘Llama3-chatqa-1.5-8b’, ‘Mistral-7B-Instruct-v0.3’, ‘Gemma-3n-e4b’의 퍼포먼스를 평가했다. ‘Gemma-3n-e4b’가 가장 좋은 모델로 평가되었다.

 두 번째로 사용자가 작성한 독후감을 적절하게 평가하는 실험하였다. 해당 실험을 위한 데이터 셋으로는 'yes24'에 공개된 독후감 중 10편을 선정했다. 
 
| 질문번호 | 모델 평가 기준 |
|---|---|
|1| 결과값 출력까지 걸리는 시간 |
|2| LLM이 평가한 점수와 코멘트가 답변에 적절한가? |
|3| LLM의 평가는 모든 답변에 일관적인가? |
|4| LLM의 평가가 글 개선에 도움이 될 것 같은가? |
|5| 요구한 형식에 따라 출력했는가? |

첫 번째 실험에 사용된 네 가지 모델과 'GPT 5'을 비교하여 평가하였다. 실험 결과 'Llama3-chatqa-1.5-8b' 모델을 제외한 나머지 모델이 서로 비슷한 결과를 도출하였고 가장 출력 시간이 짧은 ‘Gemma-3n-e4b’ 모델이 가장 최적의 모델이라 판단되었다.

# 결론

 사용자가 동화를 읽으면서 궁금한 점을 오프라인에서도 LLM에 질의응답이 가능하고, 동화를 읽은 후에는 독후감 작성 및 평가를 받을 수 있는 새로운 인터렉티브 동화 시스템을 제안한다. 독후감에 대한 적절한 평가를 제공하는지를 기준으로 모델을 선정했다.실제 아이들의 독후감을 기반으로 실험한 결과, Google에서 발표한 'Gemma-3n-e4b' 모델이 가장 적합하다는 판단을 내렸다.
 실제 아이들의 독후감을 통해 모델의 출력을 평가하였지만, 학부모와 아동의 실제 사용자들의 경험과 이를 평가하는 과정이 추가로 필요할 것이다. 실제 사용자의 피드백을 반영하는 연구가 필요하다.
 향후 연구에서는 사용자의 나이가 5~9세인 것을 고려하여, 아동들이 평리하게 사용할 수 있는 UI/UX 디자인 개선이 필요하다. 또한, 동화 읽기 중 질의응답 기능에서 모델의 응답 속도를 높여, 실시간 소통이 원활하도록 개선해야 한다. 이러한 개선은 질의응답과 독후감 평가 시간이 빨라져, 더욱 만족도가 높은 서비스를 제공할 수 있을 것이다.

***



# Project Introduction
### Project Title
LLM Model Comparison and Optimal Application for Interactive Fairy Tale Q&A and Book Report Service Using an Embedding-Based Database

### Project Summary
 This project proposes an interactive reading service that provides personalized post-reading reflections and story summaries based on traditional fairy tales.By using original fairy tales without altering the original authors' intentions, the service allows users to engage in personalized post-reading activities after completing a story.The system integrates a Local Large Language Model (LLM), enabling users to ask questions about the story in real time while reading. This feature allows users to interact with the LLM and receive answers even in an offline environment.Through a series of questions and answers, users' thoughts and reflections are collected and stored in a database. Furthermore, the LLM analyzes users' written responses across three key areas: Concentration, Expressive Ability, and Creativity. By combining interactive reading, personalized reflection, and AI-based evaluation, this project aims to provide an educational reading experience that encourages active engagement and creative thinking.

### Introduction
 Unlike conventional interactive fairy tale systems, this project enables users to interact with the story while reading and provides a feature for writing book reviews after completing the story. The proposed interactive storytelling system uses a Large Language Model (LLM) to analyze users' written reflections and evaluate them in three key areas: concentration, expressive ability, and creativity. To provide an environment where users can ask questions and receive answers even without an internet connection, this system utilizes LM Studio. An appropriate language model from the models available in LM Studio is selected and integrated into the system.
 This service was developed in a Windows Server environment using Visual Studio Code (VS Code). The programming languages used for development include Python, Java, JavaScript, HTML, and CSS. Flask was used to build the server, while MySQL was used to store and manage data. The system was designed and implemented to operate without requiring a dedicated GPU, allowing it to run in a CPU-based environment.

### Main Body
<img width="1737" height="790" alt="본론" src="https://github.com/user-attachments/assets/a722cbf5-dbe1-49de-a768-c0c0d62da654" />

This service consists of two main components: Fairy Tale Reading and Post-Reading Activities.

1. Fairy Tale Reading

Users can read fairy tales while listening to the built-in MP3 audio available on each story page. If users have any questions while reading, they can ask the LLM directly using either voice or text input. The LLM generates answers, which are also delivered through voice output.


2. Post-Reading Activities

After completing a fairy tale, users can participate in post-reading activities. Child users can answer built-in comprehension and reflection questions or respond to custom questions entered by their parents. Once users submit their written reflections, the LLM evaluates their responses based on predefined evaluation criteria. The evaluation results are then presented to the users. The questions are categorized into the following evaluation areas:

| Question No. | Evaluation Category	Question |
|---|---|
|1| Expressive Ability	Write down what you would like to say to a character in the fairy tale. |
|2| Creativity	Imagine what would happen if you entered the world of "[Story Title]". How would the story unfold? |
|3-1| Concentration	What did you think and feel after reading "[Story Title]"? |
|3-2| Concentration	A question entered by the parent user |


3. Question and Answer Management

When users interact with the LLM, their questions and the corresponding answers are stored in the database. This allows the system to provide responses more efficiently to previously submitted or semantically similar questions. For example, questions such as "What is grass?" and "What does grass mean?" may have different wording but convey similar meanings. The system can recognize their semantic similarity and retrieve relevant answers.


4. Personalized Concentration Evaluation

The questions presented to users vary depending on whether they have interacted with the LLM during the fairy tale reading process. When users have interacted with the LLM: The question they entered during the reading session is displayed as Question 3-2. When users have not interacted with the LLM: The predefined question (Question 3-1) is displayed instead.

Users receive higher concentration scores when their written responses are semantically similar to the LLM's expected answers. This similarity is evaluated using Cosine Similarity.

LLM Model Selection

Two experiments were conducted to select the most suitable LLM for this project.

1. Experiment 1: Evaluating Real-Time Question Answering

The first experiment evaluated whether the LLM could provide appropriate answers to users' questions while they were reading fairy tales.

The models were evaluated based on the following four criteria:

| No. | Evaluation Criteria |
|---|---|
|1| Response generation time |
|2| Whether the LLM provides appropriate answers based on the fairy tale's content |
|3| Consistency of the LLM's responses across different answers |
|4| Whether the LLM uses language appropriate for children |


Four models were tested and compared:

OpenHermes-2.5-Mistral-7B
Llama3-chatqa-1.5-8b
Mistral-7B-Instruct-v0.3
Gemma-3n-e4b

Based on the experimental results, Gemma-3n-e4b was identified as the best-performing model.


2. Experiment 2: Evaluating Post-Reading Reflections

The second experiment evaluated the models' ability to assess users' written reflections appropriately. For the evaluation dataset, ten book reviews published on YES24 were selected. The models were evaluated based on the following five criteria:

| No. | Evaluation Criteria |
|---|---|
|1| Response generation time |
|2| Appropriateness of the evaluation scores and feedback provided by the LLM |
|3| Consistency of the LLM's evaluations across different responses |
|4| Whether the LLM's feedback is helpful for improving the user's writing |
|5| Whether the output follows the requested format |


The four models used in the first experiment were compared with GPT-5. The experimental results showed that all models, except Llama3-chatqa-1.5-8b, produced relatively similar evaluation results. Considering its shorter response generation time and comparable evaluation performance, Gemma-3n-e4b was selected as the most suitable model for this project.

### Conclusion

 This project proposes a new interactive fairy tale system that enables users to ask questions and receive answers from an LLM even in an offline environment while reading stories. After completing a fairy tale, users can also write book reviews and receive AI-based evaluations of their writing.

 The LLM was selected based on its ability to provide appropriate evaluations of users' written reflections. Experimental results using actual children's book reviews indicated that Gemma-3n-e4b, developed by Google, was the most suitable model for this system.

 Although the model's outputs were evaluated using actual children's book reviews, further research is needed to assess the experiences of real users, including both children and their parents. Future studies should incorporate feedback from actual users to improve the system and evaluate its effectiveness in real-world settings.

 For future development, improvements to the UI/UX design are necessary, considering that the target users are children aged 5–9. The interface should be designed to ensure ease of use and accessibility for young children.

 In addition, the response speed of the LLM during the reading and question-answering process needs to be improved to enable smoother real-time interactions. These improvements could reduce the time required for both question answering and post-reading evaluations, ultimately providing users with a more satisfying experience.


