#导入前端框架streamlit
import streamlit as st
#导入记忆类型为ConversationBufferMemory
from langchain.memory import ConversationBufferMemory
#导入导入AI请求函数
from airequest import qa_agent

#网页标题
st.title("📑 AI智能PDF问答工具")

#插入侧边栏
with st.sidebar:
    openai_api_key = st.text_input("请输入OpenAI API密钥：", type="password")
    st.markdown("[获取OpenAI API key](https://platform.openai.com/account/api-keys)")

#当会话状态里没有memory时(=没有消息),初始化记忆
if "memory" not in st.session_state:
    st.session_state["memory"] = ConversationBufferMemory(
        return_messages=True,
        memory_key="chat_history",
        output_key="answer"
    )

#插入文件上传器,type为允许的文件后缀
uploaded_file = st.file_uploader("上传你的PDF文件：", type="pdf")

#插入文本输入框,获取用户的问题,disabled参数控制输入框是否允许输入
question = st.text_input("对PDF的内容进行提问", disabled=not uploaded_file)

#若外部文件、用户问题已输入，但没有输入密钥
if uploaded_file and question and not openai_api_key:
    st.info("请输入你的OpenAI API密钥")

#若密钥、外部文件、用户问题都输入完整
if uploaded_file and question and openai_api_key:
    #创建加载组件
    with st.spinner("AI正在思考中，请稍等..."):
        #获得AI的回复
        response = qa_agent(openai_api_key, st.session_state["memory"],
                            uploaded_file, question)
    #展示AI的回复
    st.write("### 答案")
    st.write(response["answer"])
    #将历史对话保存到当前会话状态里
    st.session_state["chat_history"] = response["chat_history"]

#若会话状态里存在历史对话
if "chat_history" in st.session_state:
    #插入折叠组件
    with st.expander("历史消息"):
        #循环展示历史对话
        for i in range(0, len(st.session_state["chat_history"]), 2):
            human_message = st.session_state["chat_history"][i]
            ai_message = st.session_state["chat_history"][i + 1]
            st.write(human_message.content)
            st.write(ai_message.content)
            #当没有循环到最后一轮对话，就给每一轮对话加一条分割线
            if i < len(st.session_state["chat_history"]) - 2:
                st.divider()