"""
Chat Interactivo con MetaAgent - Versión 2.0 con Memoria Híbrida

Este módulo implementa una interfaz de chat por consola donde:
- El usuario puede hacer preguntas libres al agente
- Puede calificar cada respuesta (1-5 estrellas)
- El sistema usa memoria híbrida (FAISS + Qdrant) para aprender
- Working memory: últimas estrategias en RAM (0.1ms)
- Long-term memory: estrategias persistentes en Qdrant (10ms)
- Promoción automática de estrategias exitosas

Comandos especiales:
- /help: Mostrar ayuda
- /stats: Mostrar estadísticas del agente y memoria híbrida
- /memory: Mostrar estado de memoria (working vs long-term)
- /history: Mostrar historial reciente
- /save: Guardar sesión manualmente
- /load: Cargar sesión anterior
- /backup: Hacer backup de working memory a long-term
- /clear: Limpiar historial
- /exit: Salir del chat

Uso:
    python3 interactive_chat.py
"""

import json
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Any

# Cargar variables de entorno desde .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from meta_agent.agent import MetaAgent
from meta_agent.hybrid_memory import HybridPromptManager

# Configuración
SESSION_FILE = "chat_session.json"
AUTOSAVE_INTERVAL = 5  # Guardar cada 5 interacciones


class InteractiveChatSession:
    """Maneja la sesión de chat interactiva con persistencia."""
    
    def __init__(self, session_file: str = SESSION_FILE):
        self.session_file = session_file
        self.agent: Optional[MetaAgent] = None
        self.session_data: Dict[str, Any] = {
            "user_id": f"user_{int(time.time())}",
            "created_at": datetime.now().isoformat(),
            "total_interactions": 0,
            "conversation_history": [],
            "ratings_given": [],
            "session_stats": {}
        }
        self.interaction_count = 0
        
    def initialize_agent(self) -> bool:
        """Inicializa el agente MetaAgent con configuración."""
        try:
            # Intentar con OpenAI real si está configurado
            api_key = os.getenv("OPENAI_API_KEY")
            if api_key and not api_key.startswith("sk-proj-REEMPLAZA"):
                print("🔑 Detectada API key de OpenAI, usando LLM real...")
                try:
                    from langchain_openai import OpenAI, OpenAIEmbeddings
                    llm = OpenAI(temperature=0.3, max_tokens=300)
                    embeddings = OpenAIEmbeddings()
                    print("✅ Conectado a OpenAI")
                except Exception as e:
                    print(f"⚠️ Error con OpenAI: {e}")
                    print(f"🔧 Detalles del error: {type(e).__name__}: {str(e)}")
                    print("🧪 Fallback: Usando LLM mock para demostración...")
                    llm, embeddings = self._get_mock_llm()
            else:
                print("🧪 Usando LLM mock para demostración...")
                llm, embeddings = self._get_mock_llm()
            
            # Determinar dimensión de embeddings basándose en el tipo real
            if hasattr(embeddings, '__class__'):
                class_name = embeddings.__class__.__name__
                if class_name == 'MockEmbeddings':
                    embedding_dim = 128
                elif 'OpenAI' in class_name:
                    embedding_dim = 1536  # OpenAI text-embedding-ada-002/3-small
                else:
                    embedding_dim = 768  # Default para otros modelos
            else:
                embedding_dim = 768
            
            print(f"🔧 Configurando embeddings: {embeddings.__class__.__name__} (dim={embedding_dim})")
            
            # Crear agente con sistema híbrido de memoria
            self.agent = MetaAgent(
                llm=llm,
                embeddings=embeddings,
                max_refinement_attempts=2,
                min_score_threshold=0.5,
                max_prompt_length=2000,
                qdrant_host="localhost",
                qdrant_port=6333,
                embedding_dim=embedding_dim
            )
            
            return True
            
        except Exception as e:
            print(f"❌ Error inicializando agente: {e}")
            return False
    
    def _get_mock_llm(self):
        """Retorna LLM y embeddings mock para testing."""
        from example import MockEmbeddings
        
        class SmartMockLLM:
            def __init__(self):
                self.call_count = 0
                
            def __call__(self, prompt: str) -> str:
                self.call_count += 1
                prompt_lower = prompt.lower()
                
                # Analizar el contexto más específicamente
                if "Fix the following issues" in prompt:
                    return "Aquí está una versión mejorada y más específica de la respuesta anterior, con mayor claridad y ejemplos concretos."
                
                # Preguntas sobre identidad
                if any(word in prompt_lower for word in ["quien eres", "who are you", "qué eres", "te llamas"]):
                    return """¡Hola! Soy MetaAgent, un asistente de IA que aprende de nuestras conversaciones.

🧠 **Lo que me hace especial:**
- Aprendo de cada interacción para mejorar mis respuestas
- Uso memoria híbrida (working + long-term) para recordar estrategias exitosas
- Me adapto a tu estilo de comunicación y preferencias

🎯 **Mi objetivo:** Ayudarte de la manera más útil posible, aprendiendo de tu feedback para ser cada vez mejor.

¿En qué puedo ayudarte hoy?"""
                
                # Planes y estrategias (solo si realmente piden un plan)
                if any(phrase in prompt_lower for phrase in ["hacer un plan", "create a plan", "estrategia para", "cómo hacer"]) and not any(word in prompt_lower for word in ["quien", "qué", "what", "who"]):
                    return """Aquí tienes un plan estructurado:
1. Análisis inicial de la situación
2. Definición de objetivos claros  
3. Desarrollo de estrategia paso a paso
4. Implementación con timeline
5. Monitoreo y ajustes continuos

¿Te gustaría que profundice en algún punto específico?"""
                
                # Explicaciones
                if any(word in prompt_lower for word in ["explain", "como funciona", "qué es", "how does"]):
                    return """Te explico de manera clara:

**Concepto principal**: [Definición concisa basada en tu pregunta]
**Cómo funciona**: [Explicación paso a paso]
**Ejemplo práctico**: [Caso de uso real]
**Consideraciones importantes**: [Puntos clave a recordar]

¿Necesitas que amplíe algún aspecto en particular?"""
                
                # Respuesta general más personalizada
                return f"""Entiendo tu consulta. Como MetaAgent, analizo tu pregunta y busco ofrecerte la respuesta más útil posible.

Basándome en el contexto que me proporcionas, puedo ayudarte considerando tanto los aspectos técnicos como prácticos de tu solicitud.

**Interacción #{self.call_count}** - Cada conversación me ayuda a aprender y mejorar.

¿Podrías ser más específico sobre lo que necesitas?"""
        
        return SmartMockLLM(), MockEmbeddings()
    
    def load_session(self, filename: Optional[str] = None) -> bool:
        """Carga una sesión anterior desde JSON."""
        file_to_load = filename or self.session_file
        
        if not os.path.exists(file_to_load):
            print(f"📁 No se encontró archivo de sesión: {file_to_load}")
            return False
        
        try:
            with open(file_to_load, 'r', encoding='utf-8') as f:
                self.session_data = json.load(f)
            
            # Restaurar contadores
            self.interaction_count = self.session_data.get("total_interactions", 0)
            
            # TODO: Restaurar estado del agente (prompts aprendidos, etc.)
            print(f"✅ Sesión cargada: {len(self.session_data['conversation_history'])} mensajes")
            print(f"📊 Interacciones totales: {self.interaction_count}")
            return True
            
        except Exception as e:
            print(f"❌ Error cargando sesión: {e}")
            return False
    
    def save_session(self, filename: Optional[str] = None) -> bool:
        """Guarda la sesión actual en JSON."""
        file_to_save = filename or self.session_file
        
        try:
            # Actualizar estadísticas antes de guardar
            self.session_data["total_interactions"] = self.interaction_count
            self.session_data["last_updated"] = datetime.now().isoformat()
            
            if self.agent:
                self.session_data["session_stats"] = self.agent.get_performance_stats()
            
            with open(file_to_save, 'w', encoding='utf-8') as f:
                json.dump(self.session_data, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Sesión guardada en: {file_to_save}")
            return True
            
        except Exception as e:
            print(f"❌ Error guardando sesión: {e}")
            return False
    
    def get_human_rating(self, response: str) -> Optional[int]:
        """Solicita y valida calificación humana 1-5."""
        while True:
            try:
                print("\n" + "⭐" * 5 + " CALIFICACIÓN " + "⭐" * 5)
                print("¿Qué tan útil fue esta respuesta?")
                print("1 ⭐ = Muy pobre  |  5 ⭐⭐⭐⭐⭐ = Excelente")
                
                rating_input = input("Tu calificación (1-5, o 'skip' para omitir): ").strip().lower()
                
                if rating_input in ['skip', 's', '']:
                    return None
                
                rating = int(rating_input)
                if 1 <= rating <= 5:
                    # Mostrar confirmación visual
                    stars = "⭐" * rating + "☆" * (5 - rating)
                    print(f"Calificación registrada: {stars} ({rating}/5)")
                    return rating
                else:
                    print("❌ Por favor ingresa un número entre 1 y 5")
                    
            except ValueError:
                print("❌ Por favor ingresa un número válido")
            except KeyboardInterrupt:
                return None
    
    def show_stats(self):
        """Muestra estadísticas de la sesión actual incluyendo memoria híbrida."""
        if not self.agent:
            print("❌ Agente no inicializado")
            return
        
        stats = self.agent.get_performance_stats()
        
        print("\n" + "📊" * 10 + " ESTADÍSTICAS " + "📊" * 10)
        print(f"🔢 Total interacciones: {stats.get('total_interactions', 0)}")
        print(f"✅ Interacciones exitosas: {stats.get('successful_interactions', 0)}")
        print(f"📈 Tasa de éxito: {stats.get('success_rate', '0%')}")
        print(f"🔄 Refinamientos intentados: {stats.get('refinement_attempts', 0)}")
        print(f"✨ Refinamientos exitosos: {stats.get('refinement_successes', 0)}")
        
        # Estadísticas de memoria híbrida
        if 'hybrid_memory' in stats:
            memory_stats = stats['hybrid_memory']
            print(f"\n🧠 MEMORIA HÍBRIDA:")
            print(f"   Working Memory: {memory_stats.get('working_memory_size', 0)}/{memory_stats.get('working_memory_capacity', 100)}")
            print(f"   Long-term Memory: {memory_stats.get('longterm_strategies', 0)} estrategias")
            print(f"   Working hits: {memory_stats.get('working_memory_hits', 0)}")
            print(f"   Long-term hits: {memory_stats.get('longterm_memory_hits', 0)}")
            print(f"   Promociones: {memory_stats.get('promotions_to_longterm', 0)}")
        
        if self.session_data["ratings_given"]:
            avg_rating = sum(self.session_data["ratings_given"]) / len(self.session_data["ratings_given"])
            print(f"⭐ Calificación promedio: {avg_rating:.1f}/5.0")
        
        print("=" * 50)
    
    def show_recent_history(self, count: int = 5):
        """Muestra historial reciente de conversaciones."""
        history = self.session_data["conversation_history"]
        
        if not history:
            print("📝 No hay historial de conversaciones")
            return
        
        print(f"\n💬 Últimas {min(count, len(history))} conversaciones:")
        print("=" * 50)
        
        for i, conv in enumerate(history[-count:], 1):
            timestamp = conv.get("timestamp", "N/A")
            user_msg = conv.get("user_message", "")[:60] + "..." if len(conv.get("user_message", "")) > 60 else conv.get("user_message", "")
            score = conv.get("final_score", 0)
            rating = conv.get("human_rating")
            
            print(f"{i}. [{timestamp}]")
            print(f"   Tú: {user_msg}")
            print(f"   Score: {score:.2f} | Rating: {'⭐' * rating if rating else 'Sin calificar'}")
        
        print("=" * 50)
    
    def handle_command(self, command: str) -> bool:
        """Maneja comandos especiales. Retorna True si debe continuar el chat."""
        cmd = command.lower().strip()
        
        if cmd in ['/exit', '/quit', '/q']:
            self.save_session()
            print("👋 ¡Hasta luego! Sesión guardada.")
            return False
        
        elif cmd in ['/help', '/h']:
            self.show_help()
        
        elif cmd in ['/stats', '/statistics']:
            self.show_stats()
        
        elif cmd in ['/memory', '/mem']:
            self.show_memory_status()
        
        elif cmd in ['/backup']:
            self.backup_memory()
        
        elif cmd in ['/history', '/hist']:
            self.show_recent_history()
        
        elif cmd in ['/save']:
            self.save_session()
        
        elif cmd.startswith('/load'):
            parts = cmd.split()
            filename = parts[1] if len(parts) > 1 else None
            self.load_session(filename)
        
        elif cmd in ['/clear']:
            confirm = input("¿Estás seguro de limpiar el historial? (y/N): ")
            if confirm.lower() in ['y', 'yes', 'sí', 'si']:
                self.session_data["conversation_history"] = []
                self.session_data["ratings_given"] = []
                print("🗑️ Historial limpiado")
        
        else:
            print(f"❌ Comando desconocido: {command}")
            self.show_help()
        
        return True
    
    def show_help(self):
        """Muestra ayuda de comandos disponibles."""
        print("\n🤖 AYUDA - COMANDOS DISPONIBLES:")
        print("=" * 40)
        print("/help     - Mostrar esta ayuda")
        print("/stats    - Ver estadísticas del agente")
        print("/memory   - Ver estado de memoria híbrida")
        print("/history  - Ver historial reciente")
        print("/save     - Guardar sesión manualmente")
        print("/load     - Cargar sesión anterior")
        print("/backup   - Backup working → long-term")
        print("/clear    - Limpiar historial")
        print("/exit     - Salir y guardar")
        print("=" * 40)
        print("💡 Tip: Califica las respuestas para ayudar al agente a aprender")
        print("🧠 El sistema usa memoria híbrida: working (RAM) + long-term (Qdrant)")
    
    def show_memory_status(self):
        """Muestra estado detallado de la memoria híbrida."""
        if not self.agent:
            print("❌ Agente no inicializado")
            return
        
        stats = self.agent.prompt_manager.get_stats()
        
        print("\n🧠 ESTADO DE MEMORIA HÍBRIDA")
        print("=" * 40)
        print(f"📱 Working Memory (RAM):")
        print(f"   Estrategias: {stats.get('working_memory_size', 0)}/{stats.get('working_memory_capacity', 100)}")
        print(f"   Hits: {stats.get('working_memory_hits', 0)}")
        
        print(f"\n🗃️ Long-term Memory (Qdrant):")
        print(f"   Estrategias: {stats.get('longterm_strategies', 0)}")
        print(f"   Hits: {stats.get('longterm_memory_hits', 0)}")
        
        print(f"\n📈 Promociones:")
        print(f"   Working → Long-term: {stats.get('promotions_to_longterm', 0)}")
        
        print(f"\n🎯 Total estrategias: {stats.get('total_strategies', 0)}")
        print("=" * 40)
    
    def backup_memory(self):
        """Hacer backup de working memory a long-term."""
        if not self.agent:
            print("❌ Agente no inicializado")
            return
        
        print("💾 Haciendo backup de working memory...")
        count = self.agent.prompt_manager.backup_to_longterm()
        print(f"✅ Backup completado: {count} estrategias promovidas")
        self.show_memory_status()
    
    def run_chat(self):
        """Loop principal del chat interactivo."""
        print("🤖 METAAGENT v2.0 - CHAT HÍBRIDO (FAISS + QDRANT)")
        print("=" * 60)
        print("¡Hola! Soy un agente que aprende usando memoria híbrida.")
        print("🧠 Working Memory (RAM) + 🗃️ Long-term Memory (Qdrant)")
        print("Escribe '/help' para ver comandos disponibles")
        print("=" * 60)
        
        # Inicializar agente
        if not self.initialize_agent():
            print("❌ No se pudo inicializar el agente. Saliendo...")
            return
        
        # Intentar cargar sesión anterior
        if os.path.exists(self.session_file):
            load_previous = input(f"📁 ¿Cargar sesión anterior? (Y/n): ").strip().lower()
            if load_previous not in ['n', 'no']:
                self.load_session()
        
        print("\n💬 ¡Empecemos a chatear! (escribe tu pregunta o comando)")
        
        try:
            while True:
                print("\n" + "-" * 50)
                user_input = input("🧑 Tú: ").strip()
                
                if not user_input:
                    continue
                
                # Manejar comandos especiales
                if user_input.startswith('/'):
                    if not self.handle_command(user_input):
                        break
                    continue
                
                # Procesar pregunta normal
                print("🤖 Agente: [Procesando...]")
                
                try:
                    # Llamar al agente
                    result = self.agent.interact(
                        user_input=user_input,
                        task_type="chat",
                        user_goal="helpful_response"
                    )
                    
                    # Mostrar respuesta
                    print(f"\n🤖 Agente:\n{result['response']}")
                    print(f"\n📊 Score automático: {result['score']:.2f}")
                    if result['refinement_attempts'] > 0:
                        print(f"🔄 Refinamientos: {result['refinement_attempts']}")
                    
                    # Solicitar calificación humana
                    human_rating = self.get_human_rating(result['response'])
                    
                    # Calcular score híbrido si hay rating
                    final_score = result['score']
                    if human_rating is not None:
                        # Fórmula híbrida: 40% automático + 60% humano
                        final_score = (result['score'] * 0.4) + (human_rating / 5.0 * 0.6)
                        print(f"📈 Score híbrido: {final_score:.2f} (auto {result['score']:.2f} + humano {human_rating}/5)")
                        self.session_data["ratings_given"].append(human_rating)
                    
                    # Guardar en historial
                    conversation_record = {
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "user_message": user_input,
                        "agent_response": result['response'],
                        "auto_score": result['score'],
                        "human_rating": human_rating,
                        "final_score": final_score,
                        "refinement_attempts": result['refinement_attempts'],
                        "meta": result['meta']
                    }
                    
                    self.session_data["conversation_history"].append(conversation_record)
                    self.interaction_count += 1
                    
                    # Auto-guardado periódico
                    if self.interaction_count % AUTOSAVE_INTERVAL == 0:
                        self.save_session()
                        print("💾 [Auto-guardado]")
                
                except Exception as e:
                    print(f"❌ Error procesando pregunta: {e}")
                    print("🔄 Intenta reformular tu pregunta")
        
        except KeyboardInterrupt:
            print("\n\n⚠️ Interrumpido por el usuario")
            self.save_session()
            print("👋 ¡Hasta luego!")


def main():
    """Función principal para ejecutar el chat."""
    session = InteractiveChatSession()
    session.run_chat()


if __name__ == "__main__":
    main()