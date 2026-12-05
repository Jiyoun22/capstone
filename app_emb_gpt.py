import os
import re
import json
import pymysql
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from gtts import gTTS
from flask import send_file
import io
from io import BytesIO

from collections import defaultdict, Counter
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from sklearn.cluster import DBSCAN
import random

app = Flask(__name__, template_folder="templates")
CORS(app)

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

# 예시: 아이 답변과 정답 비교
def similarity_score(answer, correct_answer):
    vectors = vectorizer.fit_transform([answer, correct_answer])
    sim = cosine_similarity(vectors[0], vectors[1])[0][0]  # 0~1
    return sim

# vectorize 함수 정의
def vectorize(text):
    global tfidf_vectorizer
    if 'tfidf_vectorizer' not in globals():
        tfidf_vectorizer = TfidfVectorizer()
        tfidf_vectorizer.fit([text])  # 초기 학습
    return tfidf_vectorizer.transform([text]).toarray()[0]


# DB 연결
connection = pymysql.connect(
    host='127.0.0.1',
    port=3306,
    user='root',
    password='1234',
    db='fairy_db',
    charset='utf8mb4',
    cursorclass=pymysql.cursors.DictCursor
)
cursor = connection.cursor()

# 임베딩 모델 로딩
model = SentenceTransformer("all-MiniLM-L6-v2", device='cpu')


  

# LM Studio 클라이언트 설정
client = OpenAI(
    base_url="http://127.0.0.1:1234/v1", 
    api_key="lm-studio" # 아무 문자열

)

# # 코사인 유사도
# def cosine_similarity(vec1, vec2):
#     v1, v2 = np.array(vec1), np.array(vec2)
#     return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

def cosine_similarity(vec1, vec2):
    v1, v2 = np.array(vec1), np.array(vec2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0  # 하나라도 0이면 유사도 0으로 처리
    return float(np.dot(v1, v2) / (norm_v1 * norm_v2))


# created_at을 'YYYY-MM-DD HH:MM' 단위로 묶기 위한 키 생성
def minute_key(dt_str_or_dt):
    """
    created_at을 'YYYY-MM-DD HH:MM' 단위로 묶기 위한 키 생성
    (서로 다른 테이블의 비슷한 시간 기록을 "같은 세션"으로 묶기 위함)
    """
    if isinstance(dt_str_or_dt, str):
        try:
            dt = datetime.strptime(dt_str_or_dt, "%Y-%m-%d %H:%M:%S")
        except:
            # 이미 포맷된 문자열일 수도 있음
            try:
                dt = datetime.strptime(dt_str_or_dt, "%Y-%m-%d %H:%M")
            except:
                return dt_str_or_dt[:16]
    else:
        dt = dt_str_or_dt
    return dt.strftime("%Y-%m-%d %H:%M")

# 질문 저장
def save_question(text, slide_index, story_title):
    try:
        page_num = slide_index + 1  # HTML상 페이지 번호와 맞추기 위한 보정
        cursor.execute("INSERT INTO questions (story_title, questions, page_num) VALUES (%s, %s, %s)", (story_title, text, page_num))
        connection.commit()
        return cursor.lastrowid
    except Exception as e:
        print("질문 저장 오류:", e)
        return None

# 질문 임베딩 저장
def save_question_embedding(qid, embedding):
    try:
        cursor.execute("INSERT INTO question_embeddings (question_id, embedding) VALUES (%s, %s)", (qid, json.dumps(embedding)))
        connection.commit()
    except Exception as e:
        print("질문 임베딩 저장 오류:", e)

# 답변 저장
def save_answer(qid, answer):
    try:
        cursor.execute("INSERT INTO answers (question_id, answers) VALUES (%s, %s)", (qid, answer))
        connection.commit()
    except Exception as e:
        print("답변 저장 오류:", e)

# 유사 질문 찾기
def find_similar_question(embedding):
    cursor.execute("SELECT question_id, embedding FROM question_embeddings")
    best_score, best_id = 0, None
    for row in cursor.fetchall():
        e = json.loads(row['embedding'])
        score = cosine_similarity(embedding, e)
        if score > best_score:
            best_score, best_id = score, row['question_id']
    return best_id if best_score > 0.9 else None

# 해당 질문의 답변 가져오기
def get_answer_by_question_id(qid):
    cursor.execute("SELECT answers FROM answers WHERE question_id = %s", (qid,))
    row = cursor.fetchone()
    return row["answers"] if row else None

# story_chunks에서 유사 문단 찾기
def find_relevant_story_chunks(embedding, story_title, top_n=3):
    cursor.execute("""
        SELECT id, chunk_text, embedding 
        FROM story_chunks 
        WHERE story_title = %s AND embedding IS NOT NULL
    """, (story_title,))
    chunks = cursor.fetchall()
    scored = []
    for row in chunks:
        chunk_emb = json.loads(row["embedding"])
        score = cosine_similarity(embedding, chunk_emb)
        scored.append((score, row["chunk_text"]))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [chunk for _, chunk in scored[:top_n]]

# GPT에게 답변 요청
def get_gpt_answer_with_context(question, context_chunks):
    story_context = "\n".join(context_chunks)
    messages = [
        {"role": "system", "content": f"이건 어린이 동화에 대한 질문이야. 아래 내용을 참고해서 아이가 이해하기 쉽고 따뜻하게 대답해줘. 3줄만 출력해줘:\n\n{story_context}"},
        {"role": "user", "content": question}
    ]
    try:
        response = client.chat.completions.create(
            model=  "gemma-3n-e4b",     # openhermes-2.5-mistral-7b  llama3-chatqa-1.5-8b   gemma-3n-e4b
            messages=messages,
            temperature=0.7,
            max_tokens=300
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print("GPT 응답 오류:", e)
        return "GPT 답변을 가져오는 중 오류가 발생했습니다."



# GPT에게 답변 요청 (mistralai/Mistral-7B-Instruct-v0.3 모델 사용시)

# def get_gpt_answer_with_context(question, context_chunks):
#     # 스토리 컨텍스트를 하나의 문자열로 결합
#     story_context = "\n".join(context_chunks)

#     # `system` 역할을 제거하고 `user`와 `assistant`만 사용
#     messages = [
#         {"role": "user", "content": f"이건 어린이 동화에 대한 질문이야. 아래 내용을 참고해서 아이가 이해하기 쉽고 따뜻하게 대답해줘. 3줄만 출력해줘:\n\n{story_context}"},
#         {"role": "assistant", "content": question}
#     ]
    
#     try:
#         # LM Studio 클라이언트를 통해 모델 호출
#         response = client.chat.completions.create(
#             model="mistralai/mistral-7b-instruct-v0.3",  # 모델 이름
#             messages=messages,  # 메시지 구조
#             temperature=0.7,     # 온도
#             max_tokens=300      # 최대 토큰 수
#         )

#         # 응답에서 결과만 추출하여 반환
#         return response.choices[0].message.content.strip()

#     except Exception as e:
#         print("GPT 응답 오류:", e)
#         return "GPT 답변을 가져오는 중 오류가 발생했습니다."




# 페이지별 질문 Top 3 클러스터 대표 질문 추출
def get_top3_questions_by_page(page_num):
    # 1. 해당 페이지의 질문과 임베딩 조회
    cursor.execute("""
        SELECT q.id, q.questions, qe.embedding
        FROM questions q
        JOIN question_embeddings qe ON q.id = qe.question_id
        WHERE q.page_num = %s
    """, (page_num,))
    rows = cursor.fetchall()

    if not rows:
        return []
    
    # 질문이 1개뿐이면 그냥 반환
    if len(rows) == 1:
        return [{"question": rows[0]['questions'], "count": 1}]

    embeddings = [json.loads(row['embedding']) for row in rows]
    questions = [row['questions'] for row in rows]

    # 2D 배열로 변환 (질문이 1개여도 안전하게 처리)
    embeddings = np.array(embeddings).reshape(-1, len(embeddings[0]))

    # 2. 클러스터링 (1개만 있어도 클러스터 인정)
    clustering = DBSCAN(eps=0.4, min_samples=1, metric='cosine').fit(embeddings)
    labels = clustering.labels_

    # 3. 클러스터별 대표 질문 추출
    cluster_map = defaultdict(list)
    for label, q in zip(labels, questions):
        if label != -1:
            cluster_map[label].append(q)

    cluster_counts = sorted(cluster_map.items(), key=lambda x: len(x[1]), reverse=True)
    top_questions = []

    # 대표 질문 추출
    for _, qs in cluster_counts[:3]:
        representative = Counter(qs).most_common(1)[0][0]
        top_questions.append({"question": representative, "count": len(qs)})

    # 4. 클러스터가 3개 미만이면, 나머지는 임의 질문으로 채우기
    if len(top_questions) < 3:
        remaining = 3 - len(top_questions)
        used_questions = set(q['question'] for q in top_questions)
        remaining_pool = [q for q in questions if q not in used_questions]
        random.shuffle(remaining_pool)
        for q in remaining_pool[:remaining]:
            top_questions.append({"question": q, "count": 1})

    return top_questions


#----------------------------------------------------------------------
# 기본 라우트
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/story", methods=["GET"])
def story_index():
    return render_template("ButterflyDream.html")

@app.route("/ButterflyDream")
def butterfly_dream():
    return render_template("ButterflyDream.html")

@app.route("/LittleMatch")
def little_match():
    return render_template("LittleMatch.html")




# 동화 중 Q&A(임베딩 기반)
@app.route("/ask", methods=["POST"])
def ask():
    print("📩 /ask 요청 들어옴!", flush=True)
    import time 
    try:
        data = request.get_json()
        story_title = data.get("story_title")
        question = data.get("question")
        slide_index = data.get("slide_index")
        if not question:
            return jsonify({"error": "질문이 없습니다."}), 400


        # [1] 임베딩 단계
        start = time.time()
        q_emb = model.encode(question).tolist()
        print(f"🔹 [1] 임베딩 완료 ({time.time() - start:.2f}s)")

        # [2] 기존 유사 질문 확인
        start = time.time()
        similar_id = find_similar_question(q_emb)
        print(f"🔹 [2] 유사 질문 검색 완료 ({time.time() - start:.2f}s)")


        q_emb = model.encode(question).tolist()
        similar_id = find_similar_question(q_emb)
        if similar_id:
            print("🔹 유사 질문 있음")
            answer = get_answer_by_question_id(similar_id)
            qid = save_question(question, slide_index, story_title)
            if qid:
                save_question_embedding(qid, q_emb)
                save_answer(qid, answer)
            return jsonify({"question": question, "answer": answer})
        

        # [3] 문맥 검색 + GPT 호출 단계
        start = time.time()
        context_chunks = find_relevant_story_chunks(q_emb, story_title)
        print(f"🔹 [3] 문맥 검색 완료 ({time.time() - start:.2f}s)")

        start = time.time()
        try:
            answer = get_gpt_answer_with_context(question, context_chunks)
        except Exception as e:
            print("❌ GPT 응답 오류:", e)
            answer = "GPT 답변을 가져오는 중 오류가 발생했습니다."
        print(f"🔹 [4] GPT 응답 완료 ({time.time() - start:.2f}s)")


        qid = save_question(question, slide_index, story_title)
        if qid:
            save_question_embedding(qid, q_emb)
            save_answer(qid, answer)

        return jsonify({"question": question, "answer": answer})

    except Exception as e:
        print(" /ask 처리 오류:", e)
        return jsonify({"error": "서버 오류 발생"}), 500



# top3_questions
@app.route("/top3_questions", methods=["GET"])
def top3_questions():
    page_num = request.args.get("page", type=int)
    if page_num is None:
        return jsonify({"error": "page 번호가 필요합니다."}), 400

    top_questions = get_top3_questions_by_page(page_num)
    return jsonify(top_questions)

# TTS
@app.route("/tts", methods=["POST"])
def tts():
    try:
        data = request.get_json()
        text = data.get("text")
        if not text:
            return jsonify({"error": "텍스트가 없습니다."}), 400
        tts_obj = gTTS(text, lang="ko")
        mp3_fp = BytesIO()
        tts_obj.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        return send_file(mp3_fp, mimetype="audio/mpeg")
    except Exception as e:
        print("❌ /tts 처리 오류:", e)
        return jsonify({"error": "TTS 오류 발생"}), 500

# 퀴즈 : 페이지 렌더
@app.route("/Quiz")
def quiz_main():
    return render_template("Quiz.html")

@app.route("/Quiz_activity")
def quiz_question_page():
    return render_template("Quiz_activity.html")

@app.route("/Quiz_home")
def quiz_home_page():
    cursor.execute("""
        SELECT DISTINCT story_title
        FROM quiz_activity
        ORDER BY story_title
    """)
    stories = [row["story_title"] for row in cursor.fetchall()]
    return render_template("Quiz_home.html", stories=stories)

@app.route("/Quiz_record")
def quiz_record_page():
    story_title = request.args.get("story")
    if not story_title:
        return render_template("Quiz_record.html", story=None, groups=[])

    cursor.execute("""
        SELECT 
            a.id, a.story_title, a.child_name, a.child_age, a.free_text, 
            a.question_texts, a.answers, a.created_at,
            f.comprehension_score, f.comprehension_comment,
            f.creativity_score, f.creativity_comment,
            f.expression_score, f.expression_comment,
            f.overall_comment
        FROM quiz_activity a
        LEFT JOIN quiz_feedback f ON a.id = f.activity_id
        WHERE a.story_title=%s
        ORDER BY a.created_at DESC
    """, (story_title,))
    activities = cursor.fetchall()

    groups = []
    for a in activities:
        qlist = json.loads(a["question_texts"]) if a["question_texts"] else []
        alist = json.loads(a["answers"]) if a["answers"] else []
        groups.append({
            "created_at": a["created_at"],
            "child_name": a["child_name"],
            "child_age": a["child_age"],
            "free_text": a["free_text"],
            "questions": qlist,
            "answers": alist,
            "feedback": {
                "comprehension_score": a.get("comprehension_score"),
                "comprehension_comment": a.get("comprehension_comment"),
                "creativity_score": a.get("creativity_score"),
                "creativity_comment": a.get("creativity_comment"),
                "expression_score": a.get("expression_score"),
                "expression_comment": a.get("expression_comment"),
                "overall_comment": a.get("overall_comment")
            }
        })

    return render_template("Quiz_record.html", story=story_title, groups=groups)



# === [자동 생성 질문 API] ===
@app.route("/quiz_auto_question_dynamic", methods=["GET"])
def quiz_auto_question_dynamic():
    story_title = request.args.get("story", "").strip()

    if not story_title:
        return jsonify({"question": f"{story_title}을(를) 읽고 느낀 점이 무엇인가요?"})

    try:
        cursor.execute("""
            SELECT questions FROM questions
            WHERE story_title=%s
        """, (story_title,))
        row = cursor.fetchone()

        if row and row["questions"]:
            # ? 기준으로 문장 나누기
            sentences = re.split(r'\?\s*', row["questions"])
            # 빈 문자열 제거, ? 다시 붙이기
            sentences = [s.strip() + "?" for s in sentences if s.strip()]

            if sentences:
                # 랜덤으로 한 문장만 선택
                chosen_question = random.choice(sentences)
            else:
                chosen_question = f"{story_title}을(를) 읽고 느낀 점이 무엇인가요?"
        else:
            chosen_question = f"{story_title}을(를) 읽고 느낀 점이 무엇인가요?"

        return jsonify({"question": chosen_question})

    except Exception as e:
        print("❌ /quiz_auto_question_dynamic 오류:", e)
        return jsonify({"question": f"{story_title}을(를) 읽고 느낀 점이 무엇인가요?"})



# === [활동 저장 및 피드백 생성] ===
@app.route("/quiz_activity/save", methods=["POST"])
def save_quiz_activity():
    """
    내장 질문3개 + 답변 저장
    """
    data = request.get_json()
    story_title = data.get("story_title")
    child_name = data.get("child_name")
    child_age = data.get("child_age")
    q1_text = data.get("q1_text")         # 질문 기록 기반(집중력)
    q2_text = data.get("q2_text")         # 인물에게 하고싶은말(표현력)
    q3_text = data.get("q3_text")         # 동화에 들어간다면(창의성)
    a1 = data.get("a1_answer")
    a2 = data.get("a2_answer")
    a3 = data.get("a3_answer")

    if not story_title:
        return jsonify({"error": "story_title이 없습니다."}), 400
    if child_age is None:
        return jsonify({"error": "child_age가 없습니다."}), 400

    questions = [
        {"text": q1_text or f"{story_title} 동화를 읽고 느낀 점이 무엇인가요?", "is_parent": False},
        {"text": q2_text or "동화 속 인물에게 해주고 싶은 말을 적어보세요.", "is_parent": False},
        {"text": q3_text or f"내가 만약 '{story_title}' 속에 들어가게 된다면, 이야기가 그 후에 어떻게 진행될지 상상해보세요.", "is_parent": False}
    ]
    answers = [a1 or "", a2 or "", a3 or ""]

    cursor.execute("""
        INSERT INTO quiz_activity (story_title, child_name, child_age, question_texts, answers)
        VALUES (%s, %s, %s, %s, %s)
    """, (story_title, child_name, int(child_age), json.dumps(questions, ensure_ascii=False), json.dumps(answers, ensure_ascii=False)))
    connection.commit()
    activity_id = cursor.lastrowid

    # 자동으로 GPT 피드백 생성
    generate_feedback_for_activity(activity_id, story_title, child_name, child_age)

    return jsonify({"id": activity_id, "message": "퀴즈 및 피드백이 저장되었습니다."})






def generate_feedback_for_activity(activity_id, story_title, child_name, child_age):
    """
    기본 질문("느낀 점")이면 → LLM 평가 수행
    랜덤 질문이면 → 정답과의 코사인 유사도 비교하여 집중력 점수 계산
    표현력, 창의성, 전체 평가는 항상 GPT 사용
    """
    cursor.execute("SELECT * FROM quiz_activity WHERE id=%s", (activity_id,))
    act = cursor.fetchone()
    if not act:
        print(f"❌ activity_id {activity_id} 없음")
        return

    qlist = json.loads(act["question_texts"]) if act["question_texts"] else []
    alist = json.loads(act["answers"]) if act["answers"] else []

    q1, q2, q3 = (qlist[i]["text"] if i < len(qlist) else "" for i in range(3))
    a1, a2, a3 = (alist[i] if i < len(alist) else "" for i in range(3))

    default_q1 = f"{story_title}을(를) 읽고 느낀 점이 무엇인가요?"
    is_default_question = (q1.strip() == default_q1.strip())

    comp_score = None
    comp_comment = ""

    if is_default_question:
        # 기본 질문 → LLM에게 집중력 점수 요청
        prompt_comp = f"""
    아이 나이: {child_age}세
    아이 이름: {child_name or '(미입력)'}

    질문: {q1}
    답변: {a1}

    이 답변의 집중력 점수(1~5점)와 한줄평을 알려주세요.
    예: 4점 - 내용 이해가 잘 되고 자신의 생각을 표현했습니다.
    """
        try:
            res_comp = client.chat.completions.create(
                model="gemma-3n-e4b",
                messages=[
                    {"role": "system", "content": "You are a kind teacher who evaluates children's comprehension."},
                    {"role": "user", "content": prompt_comp}
                ],
                temperature=0.7,
                max_tokens=150
            )
            comp_text = res_comp.choices[0].message.content.strip()
            m_comp = re.search(r"(\d+)", comp_text)
            comp_score = int(m_comp.group(1)) if m_comp else 0
            comp_comment = comp_text
        except Exception as e:
            print("GPT 집중력 평가 오류:", e)
            comp_score = 0
            comp_comment = ""
    else:
        # 랜덤 질문 → 코사인 유사도 계산
        cursor.execute("SELECT answers FROM fairy_db.answers LIMIT 1")
        row = cursor.fetchone()
        correct_answer = row['answers'] if row else ""

        vec_a1 = vectorize(a1)
        vec_correct = vectorize(correct_answer)
        sim = cosine_similarity(vec_a1, vec_correct)

        if sim >= 0.8: comp_score = 5
        elif sim >= 0.6: comp_score = 4
        elif sim >= 0.4: comp_score = 3
        elif sim >= 0.2: comp_score = 2
        else: comp_score = 1

        comp_comment = f"정답과의 유사도: {sim:.2f}"

    # 별점 변환 함수
    def star_rating(score):
        if score is None: return ""
        return "⭐" * score + "☆" * (5 - score)

    # GPT 피드백 생성 (표현력, 창의성, 전체 평가)
    prompt = f"""
아이 나이: {child_age}세
아이 이름: {child_name or '(미입력)'}

[느낀점 / 창의성 관련]
1. {q1}
→ {a1}

[표현력 관련 질문과 답변]
2. {q2}
→ {a2}

[창의성 관련 질문과 답변]
3. {q3}
→ {a3}

다음 항목별로 평가해줘.
1⃣ 집중력(1~5점) + 한줄평
2⃣ 표현력 (1~5점) + 한줄평
3⃣ 창의성(1~5점) + 한줄평
4⃣ 전체평가: 아이의 나이 수준을 고려해 좋은 점 한줄 + 발전하면 좋을 점 한줄
"""

    try:
        res = client.chat.completions.create(
            model="gemma-3n-e4b",
            messages=[
                {"role": "system", "content": "You are a kind teacher who evaluates children's story comprehension."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        fb_text = res.choices[0].message.content.strip()
    except Exception as e:
        print("GPT 피드백 오류:", e)
        fb_text = ""

    # GPT 응답 파싱
    expr_score = creat_score = 0
    expr_comment = creat_comment = overall_comment = ""
    mode = None

    for line in fb_text.splitlines():
        line_clean = re.sub(r"[^\w\s\.,가-힣\(\)/]", "", line).strip()
        if not line_clean:
            continue

        m_expr = re.search(r"집중력.*\((\d+)점\)", line_clean)
        if m_expr:
            expr_score = int(m_expr.group(1))
            mode = "expr"
            expr_comment += re.sub(r"집중력.*\(\d+점\)", "", line_clean).strip() + " "
            continue

        m_expr = re.search(r"표현력.*\((\d+)점\)", line_clean)
        if m_expr:
            expr_score = int(m_expr.group(1))
            mode = "expr"
            expr_comment += re.sub(r"표현력.*\(\d+점\)", "", line_clean).strip() + " "
            continue

        m_creat = re.search(r"창의성.*\((\d+)점\)", line_clean)
        if m_creat:
            creat_score = int(m_creat.group(1))
            mode = "creat"
            creat_comment += re.sub(r"창의성.*\(\d+점\)", "", line_clean).strip() + " "
            continue

        if "전체 평가" in line_clean or "전체적인 평가" in line_clean:
            mode = "overall"
            continue

        if mode == "expr": expr_comment += line_clean + " "
        elif mode == "creat": creat_comment += line_clean + " "
        elif mode == "overall": overall_comment += line_clean + " "

    expr_comment = expr_comment.strip()
    creat_comment = creat_comment.strip()
    overall_comment = overall_comment.strip()

    # 최종 결과 DB 저장
    cursor.execute("""
        INSERT INTO quiz_feedback (
            activity_id, story_title, child_name, child_age,
            comprehension_score, comprehension_comment,
            expression_score, expression_comment,
            creativity_score, creativity_comment,
            overall_comment
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """, (
        activity_id, story_title, child_name, child_age,
        comp_score, f"{star_rating(comp_score)} {comp_comment}",
        expr_score, expr_comment,
        creat_score, creat_comment,
        overall_comment
    ))
    connection.commit()





@app.route("/quiz_feedback/analyze", methods=["POST"])
def analyze_feedback():
    """
    특정 활동(activity_id)의 GPT 피드백을 JSON으로 반환 (분석용)
    """
    data = request.get_json()
    activity_id = data.get("activity_id")

    if not activity_id:
        return jsonify({"error": "activity_id가 없습니다."}), 400

    cursor.execute("""
        SELECT 
            story_title, child_name, child_age,
            comprehension_score, comprehension_comment,
            creativity_score, creativity_comment,
            expression_score, expression_comment,
            overall_comment, 
            DATE_FORMAT(created_at, '%%Y-%%m-%%d %%H:%%i') AS created_at
        FROM quiz_feedback
        WHERE activity_id = %s
    """, (activity_id,))
    fb = cursor.fetchone()

    if not fb:
        return jsonify({"error": "해당 활동의 피드백이 없습니다."}), 404

    # JSON 응답
    return jsonify({
        "story_title": fb["story_title"],
        "child_name": fb["child_name"],
        "child_age": fb["child_age"],
        "scores": {
            "comprehension": fb["comprehension_score"],
            "creativity": fb["creativity_score"],
            "expression": fb["expression_score"]
        },
        "comments": {
            "comprehension": fb["comprehension_comment"],
            "creativity": fb["creativity_comment"],
            "expression": fb["expression_comment"],
            "overall": fb["overall_comment"]
        },
        "created_at": fb["created_at"]
    })

@app.route("/quiz_feedback/show/<int:activity_id>")
def show_feedback(activity_id):
    """
    특정 활동의 GPT 피드백 결과 페이지 렌더링
    """
    cursor.execute("""
        SELECT 
            f.story_title, f.child_name, f.child_age,
            f.comprehension_score, f.comprehension_comment,
            f.creativity_score, f.creativity_comment,
            f.expression_score, f.expression_comment,
            f.overall_comment, f.created_at
        FROM quiz_feedback f
        WHERE f.activity_id = %s
    """, (activity_id,))
    fb = cursor.fetchone()

    if not fb:
        return render_template("Quiz_feedback.html", feedback=None)

    return render_template("Quiz_feedback.html", feedback=fb)

@app.route("/quiz_feedback/story", methods=["GET"])
def get_feedback_by_story():
    """
    특정 동화(story_title)에 대한 모든 GPT 피드백 JSON 조회
    """
    story_title = request.args.get("story")
    if not story_title:
        return jsonify({"error": "story_title이 필요합니다."}), 400

    cursor.execute("""
        SELECT 
            id, activity_id, story_title, child_name, child_age,
            comprehension_score, creativity_score, expression_score,
            overall_comment,
            DATE_FORMAT(created_at, '%%Y-%%m-%%d %%H:%%i') AS created_at
        FROM quiz_feedback
        WHERE story_title = %s
        ORDER BY created_at DESC
    """, (story_title,))

    return jsonify(cursor.fetchall())




# 서버 실행
if __name__ == "__main__":
    app.run(debug=True)

#----------------------------------------------------------------------