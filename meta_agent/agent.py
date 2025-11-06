"""
Implementación de MetaAgent y MetaPromptManager.

Versión 2.0 con Sistema de Memoria Híbrida:
- MetaPromptManager: DEPRECADO - usar HybridPromptManager
- MetaAgent: actualizado para usar sistema híbrido FAISS + Qdrant
- HybridPromptManager: combina working memory (FAISS) + long-term (Qdrant)

Notas:
- Este módulo usa LangChain para abstracción de LLMs y embeddings
- Sistema de memoria inspirado en neurociencia cognitiva
- Working memory: últimas estrategias en RAM (0.1ms)
- Long-term memory: todas las estrategias en Qdrant (10ms)
- Promoción automática basada en success scores y frecuencia de uso

"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from dataclasses import dataclass, field

# Import del nuevo sistema híbrido
from .hybrid_memory import HybridPromptManager

# LangChain wrappers (mantenemos compatibilidad)
try:
    from langchain import OpenAI
    from langchain.embeddings import OpenAIEmbeddings
    from langchain.vectorstores import Chroma
    from langchain.schema import BaseLanguageModel
except Exception:
    # Import fallbacks if packages are not installed
    OpenAI = object
    OpenAIEmbeddings = object
    Chroma = object
    BaseLanguageModel = object

import numpy as np


@dataclass
class PromptStrategy:
    """Contenedor simple para una estrategia de prompt guardada.

    Atributos:
    - prompt_text: texto del prompt/plantilla
    - metadata: diccionario con metadatos (task_type, goal, created_at, score promedio, etc)
    - embedding: vector de embedding (opcional, se puede generar al guardar)
    """

    prompt_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None


class MetaPromptManager:
    """Administra prompt strategies y un vector store para recuperarlas por similitud.

    Implementación mínima usando Chroma (LangChain). Si no desea Chroma, puede
    pasar un objeto compatible con la API (add_texts, similarity_search_by_vector).
    """

    def __init__(self, embeddings=None, chroma_collection: Optional[str] = "meta_prompts"):
        # embeddings: instancia de LangChainEmbeddings o cualquier objeto que implemente embed_documents
        self.embeddings = embeddings
        self.chroma_collection = chroma_collection
        self._vector_store = None

        # cache local simple de estrategias (mirror del vector DB)
        self._strategies: List[PromptStrategy] = []

    def init_vector_store(self, persist_directory: Optional[str] = None):
        """Inicializa el vector store Chroma si embeddings están disponibles.

        persist_directory: ruta local para persistencia (opcional).
        """
        if self.embeddings is None:
            raise RuntimeError("Necesitas proporcionar un objeto de embeddings para inicializar el vector store")

        # Crear Chroma vector store (LangChain)
        self._vector_store = Chroma(collection_name=self.chroma_collection,
                                    embedding_function=self.embeddings,
                                    persist_directory=persist_directory)

    def add_strategy(self, prompt_text: str, metadata: Optional[Dict[str, Any]] = None):
        """Agregar una nueva estrategia. Guarda en vector store si está inicializado.

        metadata puede incluir: task_type, goal, created_at, success_score, etc.
        """
        metadata = metadata or {}
        ps = PromptStrategy(prompt_text=prompt_text, metadata=metadata)

        if self.embeddings is not None and hasattr(self.embeddings, "embed_documents"):
            emb = self.embeddings.embed_documents([prompt_text])[0]
            ps.embedding = emb

        self._strategies.append(ps)

        if self._vector_store is not None:
            # Chroma expects texts and metadata
            self._vector_store.add_texts(texts=[prompt_text], metadatas=[metadata])

        return ps

    def retrieve_similar(self, context: str, k: int = 3) -> List[PromptStrategy]:
        """Recupera hasta k estrategias similares al contexto.

        Usa embeddings para el contexto y busca en Chroma si está disponible; sino hace un
        fallback por similitud con los embeddings cacheados.
        """
        if self.embeddings is None:
            # fallback: return last k
            return list(reversed(self._strategies))[:k]

        context_emb = None
        if hasattr(self.embeddings, "embed_query"):
            try:
                context_emb = self.embeddings.embed_query(context)
            except Exception:
                context_emb = self.embeddings.embed_documents([context])[0]
        else:
            context_emb = self.embeddings.embed_documents([context])[0]

        results: List[PromptStrategy] = []

        if self._vector_store is not None:
            docs = self._vector_store.similarity_search_by_vector(context_emb, k=k)
            for d in docs:
                results.append(PromptStrategy(prompt_text=d.page_content, metadata=d.metadata))
            return results

        # fallback local similarity over cached embeddings
        sims: List[Tuple[float, PromptStrategy]] = []
        for s in self._strategies:
            if s.embedding is None:
                continue
            sim = self._cosine_sim(context_emb, s.embedding)
            sims.append((sim, s))

        sims.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in sims[:k]]

    def refine_prompt_based_on_feedback(self, old_prompt: str, feedback: Dict[str, Any]) -> str:
        """Reglas simples para refinar un prompt dado un feedback.

        feedback puede incluir: 'reason' (texto), 'success' (bool), 'issues' (lista de strings)
        Retorna un nuevo prompt refinado (cadena).
        """
        # Regla 1: si hay issues concretas, añadir una sección 'Constraints' al prompt
        issues = feedback.get("issues") or []
        reason = feedback.get("reason", "")

        refined = old_prompt.strip()
        if issues:
            # Añadir petición explícita para corregir los issues
            refined += "\n\n# Constraints / Fix the following issues: " + ", ".join(issues)

        if reason:
            refined += "\n\n# Feedback reasoning: " + reason

        # Si existe un 'desired_style' en metadata, pedirlo explícitamente
        desired_style = feedback.get("desired_style")
        if desired_style:
            refined += f"\n\n# Please respond in style: {desired_style}"

        # pequeña heurística: si el prompt es muy corto, agregar plantilla de salida
        if len(refined) < 100:
            refined += "\n\n# Output format: Provide a concise numbered list with steps and a short summary."

        return refined

    @staticmethod
    def _cosine_sim(a, b):
        a = np.array(a, dtype=float)
        b = np.array(b, dtype=float)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class MetaAgent:
    """Agente que aprende de su interacción y refina prompts usando memoria híbrida.

    Versión 2.0 con Sistema Híbrido:
    - Working Memory (FAISS): Últimas estrategias en RAM (súper rápida)
    - Long-term Memory (Qdrant): Todas las estrategias persistentes
    - Promoción automática: Estrategias exitosas van de working → long-term
    
    Contrato:
    - interact(user_input, task_goal=None) -> devuelve response_text, score
    - mantiene `interaction_history` con entradas: input, prompt_used, response, score, meta
    - usa HybridPromptManager para memoria distribuida
    
    Guardrails de seguridad:
    - max_refinement_attempts: límite de reintentos por interacción
    - min_score_threshold: score mínimo para considerar guardar estrategia
    - max_prompt_length: límite de caracteres para evitar prompts excesivamente largos
    """

    def __init__(self, llm: Any = None, embeddings=None, 
                 prompt_manager: Optional[HybridPromptManager] = None,
                 max_refinement_attempts: int = 2, 
                 min_score_threshold: float = 0.6, 
                 max_prompt_length: int = 4000,
                 qdrant_host: str = "localhost",
                 qdrant_port: int = 6333,
                 embedding_dim: int = 768):
        # llm: un objeto de LangChain o compatible que implementa .generate o .__call__
        self.llm = llm
        self.embeddings = embeddings
        
        # Sistema híbrido de memoria
        if prompt_manager is not None:
            self.prompt_manager = prompt_manager
        else:
            self.prompt_manager = HybridPromptManager(
                embeddings=embeddings,
                qdrant_host=qdrant_host,
                qdrant_port=qdrant_port,
                collection_name="meta_prompts",
                working_memory_size=100,
                embedding_dim=embedding_dim
            )

        # historial de interacciones
        self.interaction_history: List[Dict[str, Any]] = []
        
        # Guardrails de seguridad
        self.max_refinement_attempts = max_refinement_attempts
        self.min_score_threshold = min_score_threshold
        self.max_prompt_length = max_prompt_length
        
        # Métricas de rendimiento
        self.total_interactions = 0
        self.successful_interactions = 0
        self.refinement_stats = {"attempts": 0, "successes": 0}

    def extract_meta_features(self, user_input: str, task_type: Optional[str] = None, user_goal: Optional[str] = None) -> Dict[str, Any]:
        """Extrae meta-features simples del input y del objetivo del usuario.

        Para un sistema real podrías usar classifiers ML para inferir el tipo de tarea,
        prioridad, tono, etc. Aquí devolvemos un diccionario minimal.
        """
        features = {
            "task_type": task_type or "unspecified",
            "user_goal": user_goal or "clarify",
            "input_length": len(user_input),
            "timestamp": time.time(),
        }
        return features

    def build_prompt(self, user_input: str, meta: Dict[str, Any]) -> str:
        """Construye un prompt usando estrategias similares del sistema híbrido."""
        context = f"User input: {user_input}\nGoal: {meta.get('user_goal')}\nTask: {meta.get('task_type')}"

        # Intentar recuperar prompts similares del sistema híbrido
        similar_results = self.prompt_manager.retrieve_similar(context, k=2, score_threshold=0.7)
        
        if similar_results:
            # Tomar la estrategia más similar y adaptarla
            source, best_strategy, similarity_score = similar_results[0]
            
            # Mostrar info de dónde viene la estrategia
            memory_type = "🧠 Working" if source == "working_memory" else "🗃️ Long-term"
            print(f"{memory_type} memory hit (similarity: {similarity_score:.2f})")
            
            base_prompt = best_strategy.prompt_text
            prompt = f"# Adapted from successful strategy (similarity: {similarity_score:.2f}):\n{base_prompt}\n\n# Current context:\n{context}\n\n# Task:\nPlease complete the task using the context above."
        else:
            # plantilla por defecto si no hay estrategias similares
            prompt = (
                f"You are an intelligent assistant.\nContext: {user_input}\nGoal: {meta.get('user_goal')}\n" 
                "Provide a clear, step-by-step answer. If you need assumptions, explicitly list them. "
                "Structure your response with numbered points when appropriate."
            )

        return prompt

    def call_llm(self, prompt: str) -> str:
        """Realiza la llamada al LLM usando la interfaz correcta de LangChain.

        Si no hay LLM, lanzamos una excepción para que el usuario provea uno o haga testing con un mock.
        """
        if self.llm is None:
            raise RuntimeError("No LLM configurado. Pasa un llm (OpenAI/Anthropic via LangChain) o un mock para tests.")

        # Probar varios protocolos de LangChain
        try:
            # Nuevo protocolo LangChain (invoke)
            if hasattr(self.llm, "invoke"):
                response = self.llm.invoke(prompt)
                # Si devuelve objeto con content
                if hasattr(response, "content"):
                    return response.content
                return str(response)
                
            # Protocolo callable legacy
            elif callable(self.llm):
                response = self.llm(prompt)
                # si devuelve objeto con `.text` o similar
                if isinstance(response, dict) and "text" in response:
                    return response["text"]
                if hasattr(response, "generations"):
                    # LangChain LLMResult
                    gen = response.generations[0][0]
                    return getattr(gen, "text", str(gen))
                return str(response)
                
            # Fallback: método generate
            elif hasattr(self.llm, "generate"):
                result = self.llm.generate([prompt])
                if hasattr(result, "generations"):
                    gen = result.generations[0][0]
                    return getattr(gen, "text", str(gen))
            
            raise RuntimeError(f"No se pudo determinar el protocolo del LLM: {type(self.llm)}")
            
        except Exception as e:
            print(f"⚠️ Error en call_llm: {e}")
            raise
            # Fallback: si llm tiene método generate
            if hasattr(self.llm, "generate"):
                result = self.llm.generate([prompt])
                if hasattr(result, "generations"):
                    gen = result.generations[0][0]
                    return getattr(gen, "text", str(gen))
            raise

    def success_score(self, response: str, expected: Optional[str] = None, feedback: Optional[Dict[str, Any]] = None, human_rating: Optional[int] = None) -> float:
        """Métrica híbrida de éxito que combina evaluación automática + calificación humana.

        Estrategias (en orden de prioridad):
        1. Si hay human_rating (1-5), combinarlo con score automático
        2. Si feedback contiene 'success' o 'rating' usarlo
        3. Si expected está dado, usar similitud de embeddings entre response y expected
        4. Si no, heurística: comprobación de longitud, estructura y keywords
        
        Parámetros:
        - human_rating: Calificación humana 1-5 (opcional)
        - feedback: Dict con información adicional
        - expected: Respuesta esperada para comparación
        
        Retorna score en [0,1].
        """
        # Calcular score automático base
        auto_score = self._calculate_automatic_score(response, expected, feedback)
        
        # Si hay calificación humana, hacer scoring híbrido
        if human_rating is not None:
            if not (1 <= human_rating <= 5):
                raise ValueError("human_rating debe estar entre 1 y 5")
            
            human_score = human_rating / 5.0  # Normalizar a [0,1]
            
            # Ponderación: 40% automático + 60% humano (configurable)
            hybrid_score = (auto_score * 0.4) + (human_score * 0.6)
            return float(np.clip(hybrid_score, 0.0, 1.0))
        
        # Si no hay rating humano, usar score automático
        return auto_score
    
    def _calculate_automatic_score(self, response: str, expected: Optional[str] = None, feedback: Optional[Dict[str, Any]] = None) -> float:
        """Calcula score automático sin intervención humana."""
        if feedback is not None:
            if "success" in feedback:
                return 1.0 if feedback["success"] else 0.0
            if "rating" in feedback:
                r = feedback["rating"]
                # normalizar asumiendo escala 0-10 o 1-5
                if r > 5:
                    return min(1.0, r / 10.0)
                return min(1.0, r / 5.0)

        if expected and self.embeddings is not None:
            try:
                emb_r = self.embeddings.embed_documents([response])[0]
                emb_e = self.embeddings.embed_documents([expected])[0]
                sim = MetaPromptManager._cosine_sim(emb_r, emb_e)
                return float(np.clip(sim, 0.0, 1.0))
            except Exception:
                pass

        # heurística por keywords: si response contiene palabras clave del expected
        if expected:
            expected_words = set(w.lower() for w in expected.split()[:10])
            resp_words = set(w.lower() for w in response.split())
            common = expected_words.intersection(resp_words)
            if not expected_words:
                return 0.0
            return float(len(common) / len(expected_words))

        # Heurísticas mejoradas para respuestas de chat general
        score = 0.0
        
        # Factor 1: Longitud apropiada
        response_len = len(response.strip())
        if response_len < 10:
            score += 0.0  # Muy corto
        elif response_len < 50:
            score += 0.3  # Corto pero aceptable
        elif response_len < 300:
            score += 0.6  # Longitud buena
        elif response_len < 800:
            score += 0.8  # Longitud ideal
        else:
            score += 0.7  # Quizás muy largo
        
        # Factor 2: Estructura (listas, párrafos, etc.)
        if any(marker in response for marker in ['1.', '2.', '•', '-', '*']):
            score += 0.1  # Bonus por estructura
        
        if '\n' in response:
            score += 0.05  # Bonus por párrafos
        
        # Factor 3: Palabras útiles
        useful_words = ['ejemplo', 'recomiendo', 'sugerencia', 'paso', 'considera', 'importante', 'clave']
        if any(word in response.lower() for word in useful_words):
            score += 0.1
        
        # Factor 4: Evitar respuestas muy genéricas
        generic_phrases = ['no puedo ayudar', 'consulta a un experto', 'depende de', 'es complejo']
        if any(phrase in response.lower() for phrase in generic_phrases):
            score -= 0.2
        
        return float(np.clip(score, 0.0, 1.0))

    def interact(self, user_input: str, task_type: Optional[str] = None, user_goal: Optional[str] = None, expected: Optional[str] = None, feedback: Optional[Dict[str, Any]] = None, human_rating: Optional[int] = None) -> Dict[str, Any]:
        """Flujo principal de interacción con guardrails de seguridad.

        - Extrae meta-features
        - Genera prompt (con MetaPromptManager)
        - Llama al LLM
        - Evalúa la respuesta (automático + humano si disponible)
        - Guarda la interacción y, si es baja, intenta refinar (máximo max_refinement_attempts veces)

        Parámetros:
        - human_rating: Calificación humana 1-5 (opcional)
        - feedback: Información adicional para evaluación
        - expected: Respuesta esperada para comparación

        Retorna un dict con: response, score, prompt_used, meta, refinement_attempts, success
        """
        self.total_interactions += 1
        refinement_attempts = 0
        best_response = None
        best_score = 0.0
        best_prompt = None
        
        meta = self.extract_meta_features(user_input, task_type=task_type, user_goal=user_goal)
        
        # Intento inicial
        prompt = self.build_prompt(user_input, meta)
        
        # Guardrail: verificar longitud del prompt
        if len(prompt) > self.max_prompt_length:
            prompt = prompt[:self.max_prompt_length] + "\n\n[Prompt truncated for safety]"
        
        try:
            response_text = self.call_llm(prompt)
            score = self.success_score(response_text, expected=expected, feedback=feedback, human_rating=human_rating)
            
            best_response = response_text
            best_score = score
            best_prompt = prompt
            
            # Guardar interacción inicial
            record = {
                "input": user_input,
                "prompt": prompt,
                "response": response_text,
                "score": score,
                "human_rating": human_rating,
                "meta": meta,
                "timestamp": time.time(),
                "attempt": 0
            }
            self.interaction_history.append(record)
            
            # Loop de refinamiento con guardrails
            current_prompt = prompt
            current_response = response_text
            current_score = score
            
            # Solo refinar si no hay calificación humana (esperamos el feedback del usuario)
            # O si la calificación humana es muy baja (1-2 estrellas)
            should_refine = (human_rating is None and current_score < 0.75) or (human_rating is not None and human_rating <= 2)
            
            while (should_refine and 
                   refinement_attempts < self.max_refinement_attempts and 
                   current_score >= self.min_score_threshold):
                
                refinement_attempts += 1
                self.refinement_stats["attempts"] += 1
                
                # Crear feedback automático si no se proporciona
                auto_feedback = feedback or {
                    "reason": f"Score bajo ({current_score:.2f}) - necesita mejorar claridad y utilidad",
                    "issues": ["clarity", "completeness", "actionability"]
                }
                
                # Si hay rating humano bajo, ajustar feedback
                if human_rating is not None and human_rating <= 2:
                    auto_feedback["issues"].extend(["user_satisfaction", "relevance"])
                    auto_feedback["reason"] = f"Calificación humana baja ({human_rating}/5) - necesita mejora significativa"
                
                # Refinar prompt
                refined_prompt = self.prompt_manager.refine_prompt_based_on_feedback(current_prompt, auto_feedback)
                
                # Guardrail: verificar longitud del prompt refinado
                if len(refined_prompt) > self.max_prompt_length:
                    print(f"⚠️ Prompt refinado excede longitud máxima ({len(refined_prompt)} > {self.max_prompt_length}). Truncando.")
                    refined_prompt = refined_prompt[:self.max_prompt_length] + "\n\n[Refined prompt truncated for safety]"
                
                try:
                    refined_response = self.call_llm(refined_prompt)
                    refined_score = self.success_score(refined_response, expected=expected, feedback=feedback, human_rating=human_rating)
                    
                    # Guardar intento refinado
                    refined_record = {
                        "input": user_input,
                        "prompt": refined_prompt,
                        "response": refined_response,
                        "score": refined_score,
                        "human_rating": human_rating,
                        "meta": {**meta, "refined": True, "attempt": refinement_attempts},
                        "timestamp": time.time(),
                        "attempt": refinement_attempts
                    }
                    self.interaction_history.append(refined_record)
                    
                    # Si mejoró, actualizar el mejor resultado
                    if refined_score > best_score:
                        best_response = refined_response
                        best_score = refined_score
                        best_prompt = refined_prompt
                        self.refinement_stats["successes"] += 1
                    
                    # Actualizar para próxima iteración
                    current_prompt = refined_prompt
                    current_response = refined_response
                    current_score = refined_score
                    
                    # Recalcular si debe seguir refinando
                    should_refine = (human_rating is None and current_score < 0.75) or (human_rating is not None and human_rating <= 2)
                    
                except Exception as e:
                    print(f"⚠️ Error en refinamiento {refinement_attempts}: {e}")
                    break
            
            # Guardar estrategia si fue exitosa (usando sistema híbrido)
            success_threshold = 0.75
            if best_score >= success_threshold:
                # El HybridPromptManager decidirá automáticamente si va a working o long-term
                self.prompt_manager.add_strategy(
                    prompt_text=best_prompt,
                    metadata={
                        "task_type": meta.get("task_type"), 
                        "user_goal": meta.get("user_goal"), 
                        "created_at": time.time(),
                        "refinement_attempts": refinement_attempts,
                        "human_rating": human_rating,
                        "source": "metaagent_interaction"
                    },
                    success_score=best_score
                )
                self.successful_interactions += 1
            
            # Estadísticas de seguridad
            if refinement_attempts >= self.max_refinement_attempts:
                print(f"⚠️ Alcanzado límite máximo de refinamientos ({self.max_refinement_attempts})")
            
            if best_score < self.min_score_threshold:
                print(f"⚠️ Score final ({best_score:.2f}) por debajo del umbral mínimo ({self.min_score_threshold})")
            
            return {
                "response": best_response, 
                "score": best_score, 
                "prompt": best_prompt, 
                "meta": meta,
                "refinement_attempts": refinement_attempts,
                "success": best_score >= success_threshold,
                "guardrails_triggered": refinement_attempts >= self.max_refinement_attempts or best_score < self.min_score_threshold,
                "human_rating": human_rating,
                "memory_stats": self.prompt_manager.get_stats()
            }
            
        except Exception as e:
            print(f"❌ Error en interacción: {e}")
            return {
                "response": f"Error: {e}", 
                "score": 0.0, 
                "prompt": prompt, 
                "meta": meta,
                "refinement_attempts": 0,
                "success": False,
                "guardrails_triggered": True,
                "human_rating": human_rating
            }
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Retorna estadísticas de rendimiento, guardrails y memoria híbrida."""
        if self.total_interactions == 0:
            return {"message": "No hay interacciones registradas"}
        
        success_rate = self.successful_interactions / self.total_interactions
        refinement_success_rate = (self.refinement_stats["successes"] / self.refinement_stats["attempts"] 
                                 if self.refinement_stats["attempts"] > 0 else 0.0)
        
        # Obtener estadísticas de memoria híbrida
        memory_stats = self.prompt_manager.get_stats()
        
        return {
            "total_interactions": self.total_interactions,
            "successful_interactions": self.successful_interactions,
            "success_rate": f"{success_rate:.2%}",
            "refinement_attempts": self.refinement_stats["attempts"],
            "refinement_successes": self.refinement_stats["successes"],
            "refinement_success_rate": f"{refinement_success_rate:.2%}",
            "guardrails": {
                "max_refinement_attempts": self.max_refinement_attempts,
                "min_score_threshold": self.min_score_threshold,
                "max_prompt_length": self.max_prompt_length
            },
            "hybrid_memory": memory_stats
        }
