"""
Ejemplo con OpenAI real y demostración de guardrails.

INSTRUCCIONES:
1. Configura tu API key: export OPENAI_API_KEY="sk-proj-tu-clave"
2. Instala dependencias: pip install openai langchain-openai
3. Ejecuta: python3 example_real_llm.py

Este ejemplo muestra:
- Conexión con OpenAI real
- Guardrails de seguridad (máximo 2 refinamientos, score mínimo 0.6)
- Métricas de rendimiento
- Casos de prueba que pueden fallar para activar refinamientos
"""

import os
from meta_agent.agent import MetaAgent, MetaPromptManager

try:
    from langchain_openai import OpenAI, OpenAIEmbeddings
    REAL_LLM_AVAILABLE = True
except ImportError:
    print("⚠️ langchain-openai no instalado. Instala con: pip install langchain-openai")
    REAL_LLM_AVAILABLE = False


def test_with_openai():
    """Prueba con OpenAI real - requiere API key configurada."""
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY no configurada. Usa:")
        print("   export OPENAI_API_KEY='sk-proj-tu-clave'")
        return
    
    if not REAL_LLM_AVAILABLE:
        print("❌ Instala langchain-openai primero: pip install langchain-openai")
        return
    
    print("🚀 Conectando con OpenAI...")
    
    # Inicializar LLM y embeddings reales
    llm = OpenAI(
        temperature=0.1,  # Baja temperatura para consistencia
        max_tokens=200,   # Límite de tokens para respuestas concisas
    )
    
    embeddings = OpenAIEmbeddings()
    
    # Crear agente con guardrails configurados
    agent = MetaAgent(
        llm=llm, 
        embeddings=embeddings,
        max_refinement_attempts=2,     # Máximo 2 refinamientos
        min_score_threshold=0.6,       # Score mínimo para continuar refinando
        max_prompt_length=3000         # Longitud máxima de prompt
    )
    
    print("✅ Agente inicializado con guardrails:")
    print(f"   - Máximo refinamientos: {agent.max_refinement_attempts}")
    print(f"   - Score mínimo: {agent.min_score_threshold}")
    print(f"   - Longitud máxima prompt: {agent.max_prompt_length}")
    
    # Caso de prueba 1: Pregunta simple (debería funcionar bien)
    print("\n" + "="*60)
    print("🧪 CASO 1: Pregunta simple")
    print("="*60)
    
    result1 = agent.interact(
        user_input="Dame 3 consejos rápidos para ser más productivo",
        task_type="advice",
        user_goal="productividad"
    )
    
    print(f"Respuesta: {result1['response'][:200]}...")
    print(f"Score: {result1['score']:.2f}")
    print(f"Refinamientos: {result1['refinement_attempts']}")
    print(f"Éxito: {result1['success']}")
    
    # Caso de prueba 2: Pregunta compleja que puede requerir refinamiento
    print("\n" + "="*60)
    print("🧪 CASO 2: Pregunta compleja con feedback específico")
    print("="*60)
    
    feedback_específico = {
        "reason": "Necesita ser más específico y actionable",
        "issues": ["muy genérico", "falta ejemplos concretos", "sin timeline"],
        "desired_style": "bullet points con fechas específicas"
    }
    
    result2 = agent.interact(
        user_input="Crea un plan completo para lanzar una startup de IA en el mercado latinoamericano",
        task_type="business_planning",
        user_goal="startup_launch",
        feedback=feedback_específico
    )
    
    print(f"Respuesta: {result2['response'][:300]}...")
    print(f"Score: {result2['score']:.2f}")
    print(f"Refinamientos: {result2['refinement_attempts']}")
    print(f"Éxito: {result2['success']}")
    print(f"Guardrails activados: {result2['guardrails_triggered']}")
    
    # Caso de prueba 3: Pregunta intencionalmente problemática
    print("\n" + "="*60)
    print("🧪 CASO 3: Pregunta problemática (para probar límites)")
    print("="*60)
    
    result3 = agent.interact(
        user_input="Explícame de manera muy técnica y detallada todos los aspectos de la teoría cuántica, relatividad, machine learning, blockchain, neurociencia, psicología cognitiva, filosofía analítica y sociología moderna en una respuesta",
        task_type="explanation",
        user_goal="comprehensive_understanding",
        expected="Una respuesta concisa y bien estructurada con ejemplos prácticos"
    )
    
    print(f"Respuesta: {result3['response'][:300]}...")
    print(f"Score: {result3['score']:.2f}")
    print(f"Refinamientos: {result3['refinement_attempts']}")
    print(f"Éxito: {result3['success']}")
    print(f"Guardrails activados: {result3['guardrails_triggered']}")
    
    # Mostrar estadísticas finales
    print("\n" + "="*60)
    print("📊 ESTADÍSTICAS FINALES")
    print("="*60)
    
    stats = agent.get_performance_stats()
    for key, value in stats.items():
        if key != "guardrails":
            print(f"{key}: {value}")
    
    print("\nGuardrails configurados:")
    for key, value in stats["guardrails"].items():
        print(f"  {key}: {value}")
    
    print(f"\n📈 Prompts guardados en memoria: {len(agent.prompt_manager._strategies)}")
    
    return agent


def demo_mock_scenarios():
    """Demo con mocks que simula escenarios de fallo para mostrar guardrails."""
    from example import MockEmbeddings
    
    class PoorMockLLM:
        """LLM que consistentemente da respuestas pobres para probar guardrails."""
        def __init__(self):
            self.calls = 0
        
        def __call__(self, prompt):
            self.calls += 1
            if "Fix the following issues" in prompt:
                return "Respuesta ligeramente mejorada pero aún insuficiente."
            return "Respuesta muy pobre y genérica sin valor."
    
    print("🧪 DEMO: Escenarios de fallo con guardrails")
    print("="*60)
    
    agent = MetaAgent(
        llm=PoorMockLLM(),
        embeddings=MockEmbeddings(),
        max_refinement_attempts=3,    # Permitir más intentos para la demo
        min_score_threshold=0.3,      # Umbral más bajo para la demo
    )
    
    result = agent.interact(
        user_input="Dame un plan detallado de negocio",
        task_type="business",
        user_goal="plan_completo",
        expected="Un plan detallado con pasos específicos, timeline y métricas"
    )
    
    print(f"Score final: {result['score']:.2f}")
    print(f"Refinamientos realizados: {result['refinement_attempts']}")
    print(f"Guardrails activados: {result['guardrails_triggered']}")
    
    stats = agent.get_performance_stats()
    print(f"Intentos de refinamiento: {stats['refinement_attempts']}")
    print(f"Refinamientos exitosos: {stats['refinement_successes']}")


if __name__ == "__main__":
    print("🤖 DEMO META-AGENT CON GUARDRAILS")
    print("="*60)
    
    choice = input("¿Quieres probar con OpenAI real (r) o demo con mocks (m)? [r/m]: ").lower().strip()
    
    if choice == 'r':
        test_with_openai()
    else:
        demo_mock_scenarios()