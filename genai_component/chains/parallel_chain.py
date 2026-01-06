from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel

load_dotenv()

llm1 = ChatGoogleGenerativeAI(model="gemini-flash-latest")

model=HuggingFaceEndpoint(model="google/gemma-2-2b-it",
    task="text-generation")

llm2 = ChatHuggingFace(llm=model)


template1 = PromptTemplate(template="Genrate a simple and short nates from the following text \n {text}", input_variables=["text"])

template2 = PromptTemplate(template="Genrate a 5 question answer of the following text \n {text}", input_variables=["text"])

template3 = PromptTemplate(template="merge the provided quiz and notes into a single document \n {notes} and quiz {quiz}", input_variables=["notes", "quiz"])


paerser = StrOutputParser()

parallel = RunnableParallel({
  "notes": template1 | llm1 | paerser,
  "quiz": template2 | llm2 | paerser
})

merge_chain = template3 | llm1 | paerser

chain = parallel | merge_chain  

text = """  Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.  """

result = chain.invoke({"text": text})

print (result)


graph = chain.get_graph()
graph.print_ascii()


