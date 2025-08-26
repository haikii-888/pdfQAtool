#导入openai的聊天模型
from langchain_openai import ChatOpenAI
#导入检索增强生成对话链
from langchain.chains import ConversationalRetrievalChain
#导入文档加载器
from langchain_community.document_loaders import PyPDFLoader
#导入字符递归分割器
from langchain_text_splitters import RecursiveCharacterTextSplitter
#导入文本嵌入模型
from langchain_openai.embeddings import OpenAIEmbeddings
#导入faiss向量数据库
from langchain_community.vectorstores import FAISS

#创建AI请求函数
def qa_agent(openai_api_key, memory, uploaded_file, question):
    #创建聊天模型
    model = ChatOpenAI(model="gpt-3.5-turbo",
                       openai_api_key=openai_api_key,
                       openai_api_base="https://api.aigc369.com/v1",
                       )

    #加载外部文档
    file_content = uploaded_file.read()  #读取外部文档
    temp_file_path = "temp.pdf" #创建临时文件路径
    with open(temp_file_path, "wb") as temp_file: #将读取的内容写入临时文件里
        temp_file.write(file_content)
    loader = PyPDFLoader(temp_file_path) #加载临时文件
    docs = loader.load() #加载临时文件

    #分割外部文档
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        separators=["\n", "。", "！", "？", "，", "、", ""]
    )
    texts = text_splitter.split_documents(docs)

    #生成嵌入模型
    embeddings_model = OpenAIEmbeddings(
        model="text-embedding-3-large",
        openai_api_key=openai_api_key,
        base_url="https://api.aigc369.com/v1",
        timeout=30,  # 将超时时间设置为30秒（可以根据需要调整）
        max_retries=2  # 增加重试次数
    )

    #将分割后的外部文档内容嵌入向量，并储存在向量数据库
    db = FAISS.from_documents(texts, embeddings_model)

    #引入检索器用于检索向量
    retriever = db.as_retriever()

    #创建检索增强生成记忆对话链
    qa = ConversationalRetrievalChain.from_llm(
        llm=model,
        retriever=retriever,
        memory=memory
    )
    #实现检索增强生成记忆对话
    response = qa.invoke({"chat_history": memory, "question": question})
    return response