"""
Ejemplo de uso de MetaAgent y MetaPromptManager.

Este script incluye un MockLLM y embeddings de juguete para demostrar el
flujo de refinamiento cuando la primera respuesta es pobre.

Para usar con OpenAI/Anthropic reemplace MockLLM y MockEmbeddings por:
 - llm = OpenAI(temperature=0.2)  # langchain
 - embeddings = OpenAIEmbeddings()
y opcionalmente inicialice el vector store: prompt_manager.init_vector_store(persist_directory="./chroma")
"""

from meta_agent.agent import MetaAgent, MetaPromptManager
import numpy as np


class MockEmbeddings:
    """Embeddings de juguete: convierte texto a vector numérico reproducible."""

    def embed_documents(self, texts):
        vecs = []
        for t in texts:
            h = abs(hash(t)) % (10 ** 8)
            rng = np.random.RandomState(int(h % 2**32))
            vec = rng.rand(128).tolist()
            vecs.append(vec)
        return vecs

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class MockLLM:
    """LLM mock que devuelve una primera respuesta pobre y una mejorada si detecta el tag 'Fix the following issues'."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        if "Fix the following issues" in prompt or "Fix the following" in prompt:
            return "Aquí está la versión corregida: pasos claros y concisos para resolverlo. Resumen: éxito." 
        if self.calls == 1:
            return "Respuesta pobre: muy genérica y no útil."
        return "Respuesta mejorada pero todavía básica."


def demo_refinement():
    embeddings = MockEmbeddings()
    pm = MetaPromptManager(embeddings=embeddings)

    # No inicializamos Chroma en el ejemplo local (no queremos requerir DB)
    llm = MockLLM()

    agent = MetaAgent(llm=llm, embeddings=embeddings, prompt_manager=pm)

    user_input = "Ayúdame a escribir un plan de acción para lanzar un producto SaaS en 3 meses"
    expected = "1) Preparación de MVP... 2) Marketing... 3) Lanzamiento suave..."  # para scoring demo

    print("--- Primera interacción ---")
    result = agent.interact(user_input, task_type="planning", user_goal="lanzamiento de producto", expected=expected)
    print("Prompt usado:\n", result["prompt"][:400], "\n")
    print("Respuesta:\n", result["response"])
    print("Score:", result["score"]) 

    print("--- Historial (últimos) ---")
    for h in agent.interaction_history[-2:]:
        print(f"score={h['score']}, prompt_len={len(h['prompt'])}")

    print("\nSi la primera respuesta fue pobre, el agente intentó refinar y reintentó.")


if __name__ == "__main__":
    demo_refinement()
