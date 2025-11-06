"""
Sistema de Memoria Híbrida para MetaAgent.

Combina FAISS (working memory - rápida) + Qdrant (long-term - persistente)
para crear un sistema de memoria similar al cerebro humano:

- Working Memory (FAISS): Últimas 100-500 estrategias en RAM (0.1ms)
- Long-term Memory (Qdrant): Todas las estrategias históricas en disco (10ms)
- Promoción automática: Estrategias exitosas van de working → long-term

Arquitectura inspirada en neurociencia cognitiva.
"""

import time
import uuid
import json
import faiss
import numpy as np
from collections import deque
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict

# Clients para vector databases
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct


@dataclass
class PromptStrategy:
    """Estrategia de prompt con metadatos completos."""
    prompt_text: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None
    strategy_id: Optional[str] = None
    created_at: Optional[float] = None
    usage_count: int = 0
    success_scores: List[float] = None
    
    def __post_init__(self):
        if self.strategy_id is None:
            self.strategy_id = str(uuid.uuid4())
        if self.created_at is None:
            self.created_at = time.time()
        if self.success_scores is None:
            self.success_scores = []
    
    @property
    def average_score(self) -> float:
        """Score promedio de todas las evaluaciones."""
        return sum(self.success_scores) / len(self.success_scores) if self.success_scores else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convertir a diccionario para serialización."""
        return asdict(self)


class HybridPromptManager:
    """
    Sistema de memoria híbrida inspirado en neurociencia cognitiva.
    
    Niveles de memoria:
    1. Working Memory (FAISS): RAM, súper rápida, últimas N estrategias
    2. Long-term Memory (Qdrant): Disco, persistente, todas las estrategias históricas
    3. Frequency Cache: Hash map para estrategias frecuentemente usadas
    """
    
    def __init__(self, 
                 embeddings=None,
                 qdrant_host: str = "localhost",
                 qdrant_port: int = 6333,
                 collection_name: str = "meta_prompts",
                 working_memory_size: int = 100,
                 embedding_dim: int = 768):
        
        self.embeddings = embeddings
        self.collection_name = collection_name
        self.working_memory_size = working_memory_size
        self.embedding_dim = embedding_dim
        
        # Working Memory (FAISS) - RAM rápida
        self.working_index = faiss.IndexFlatIP(embedding_dim)
        self.working_buffer = deque(maxlen=working_memory_size)  # Ring buffer
        self.working_metadata = deque(maxlen=working_memory_size)
        
        # Long-term Memory (Qdrant) - Persistente
        self.qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
        
        # Frequency Cache - Estrategias más usadas
        self.frequency_cache: Dict[str, int] = {}
        
        # Métricas de performance
        self.stats = {
            "total_strategies": 0,
            "working_memory_hits": 0,
            "longterm_memory_hits": 0,
            "promotions_to_longterm": 0,
            "cache_hits": 0
        }
        
        # Inicializar collection de Qdrant
        self._init_qdrant_collection()
    
    def _init_qdrant_collection(self):
        """Inicializar collection en Qdrant si no existe."""
        try:
            collections = self.qdrant_client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                print(f"🗃️ Creando collection '{self.collection_name}' en Qdrant...")
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                print(f"✅ Collection '{self.collection_name}' creada")
            else:
                print(f"✅ Collection '{self.collection_name}' ya existe")
                
        except Exception as e:
            print(f"⚠️ Error inicializando Qdrant collection: {e}")
    
    def add_strategy(self, prompt_text: str, metadata: Optional[Dict[str, Any]] = None, 
                    embedding: Optional[List[float]] = None, success_score: Optional[float] = None):
        """
        Añadir nueva estrategia al sistema híbrido.
        
        Flujo:
        1. Siempre añadir a working memory (FAISS)
        2. Si score > threshold, añadir también a long-term (Qdrant)
        3. Actualizar frequency cache y considerar promociones
        """
        metadata = metadata or {}
        
        # Crear estrategia
        strategy = PromptStrategy(
            prompt_text=prompt_text,
            metadata=metadata,
            embedding=embedding
        )
        
        if success_score is not None:
            strategy.success_scores.append(success_score)
        
        # Generar embedding si no se proporciona
        if embedding is None and self.embeddings is not None:
            try:
                if hasattr(self.embeddings, 'embed_documents'):
                    embedding = self.embeddings.embed_documents([prompt_text])[0]
                else:
                    embedding = self.embeddings.embed_query(prompt_text)
                strategy.embedding = embedding
            except Exception as e:
                print(f"⚠️ Error generando embedding: {e}")
                return None
        
        # 1. Añadir a working memory (siempre)
        if embedding is not None:
            embedding_array = np.array([embedding], dtype=np.float32)
            self.working_index.add(embedding_array)
            self.working_buffer.append(strategy)
            self.working_metadata.append(strategy.to_dict())
        
        # 2. Decidir si promover a long-term memory
        should_promote = self._should_promote_to_longterm(strategy, success_score)
        
        if should_promote:
            self._promote_to_longterm(strategy)
        
        # 3. Actualizar frequency cache
        strategy_hash = hash(prompt_text)
        self.frequency_cache[strategy_hash] = self.frequency_cache.get(strategy_hash, 0) + 1
        
        # 4. Actualizar estadísticas
        self.stats["total_strategies"] += 1
        
        return strategy
    
    def _should_promote_to_longterm(self, strategy: PromptStrategy, success_score: Optional[float]) -> bool:
        """Decidir si una estrategia debe ser promovida a long-term memory."""
        # Criterio 1: Score alto
        if success_score is not None and success_score >= 0.8:
            return True
        
        # Criterio 2: Score promedio alto con múltiples evaluaciones
        if len(strategy.success_scores) >= 2 and strategy.average_score >= 0.75:
            return True
        
        # Criterio 3: Estrategia usada frecuentemente
        strategy_hash = hash(strategy.prompt_text)
        usage_count = self.frequency_cache.get(strategy_hash, 0)
        if usage_count >= 5:  # Usada 5+ veces
            return True
        
        return False
    
    def _promote_to_longterm(self, strategy: PromptStrategy):
        """Promover estrategia a long-term memory (Qdrant)."""
        try:
            if strategy.embedding is None:
                print("⚠️ No se puede promover estrategia sin embedding")
                return
            
            # Crear point para Qdrant
            point = PointStruct(
                id=strategy.strategy_id,
                vector=strategy.embedding,
                payload={
                    "prompt_text": strategy.prompt_text,
                    "metadata": strategy.metadata,
                    "created_at": strategy.created_at,
                    "usage_count": strategy.usage_count,
                    "success_scores": strategy.success_scores,
                    "average_score": strategy.average_score
                }
            )
            
            # Insertar en Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=[point]
            )
            
            self.stats["promotions_to_longterm"] += 1
            print(f"🎯 Estrategia promovida a long-term (score: {strategy.average_score:.2f})")
            
        except Exception as e:
            print(f"⚠️ Error promoviendo a long-term: {e}")
    
    def retrieve_similar(self, context: str, k: int = 3, score_threshold: float = 0.7) -> List[Tuple[str, PromptStrategy, float]]:
        """
        Buscar estrategias similares usando memoria híbrida.
        
        Flujo de búsqueda:
        1. Working memory (FAISS) - súper rápida
        2. Long-term memory (Qdrant) - si no hay suficientes resultados
        
        Returns: Lista de (source, strategy, score)
        """
        if self.embeddings is None:
            print("⚠️ No hay embeddings disponibles para búsqueda")
            return []
        
        # Generar embedding para contexto
        try:
            if hasattr(self.embeddings, 'embed_query'):
                context_embedding = self.embeddings.embed_query(context)
            else:
                context_embedding = self.embeddings.embed_documents([context])[0]
        except Exception as e:
            print(f"⚠️ Error generando embedding para contexto: {e}")
            return []
        
        results = []
        
        # 1. Buscar en working memory (FAISS) - 0.1ms
        if self.working_index.ntotal > 0:
            try:
                search_k = min(k, self.working_index.ntotal)
                context_array = np.array([context_embedding], dtype=np.float32)
                scores, indices = self.working_index.search(context_array, search_k)
                
                for i, (idx, score) in enumerate(zip(indices[0], scores[0])):
                    if score >= score_threshold and idx < len(self.working_buffer):
                        strategy = self.working_buffer[idx]
                        results.append(("working_memory", strategy, float(score)))
                        self.stats["working_memory_hits"] += 1
                        
            except Exception as e:
                print(f"⚠️ Error en búsqueda working memory: {e}")
        
        # 2. Si no hay suficientes resultados, buscar en long-term (Qdrant) - 10ms
        if len(results) < k:
            try:
                remaining_k = k - len(results)
                search_results = self.qdrant_client.search(
                    collection_name=self.collection_name,
                    query_vector=context_embedding,
                    limit=remaining_k,
                    score_threshold=score_threshold
                )
                
                for hit in search_results:
                    strategy = PromptStrategy(
                        prompt_text=hit.payload["prompt_text"],
                        metadata=hit.payload["metadata"],
                        strategy_id=hit.id,
                        created_at=hit.payload.get("created_at"),
                        usage_count=hit.payload.get("usage_count", 0),
                        success_scores=hit.payload.get("success_scores", [])
                    )
                    results.append(("longterm_memory", strategy, hit.score))
                    self.stats["longterm_memory_hits"] += 1
                    
            except Exception as e:
                print(f"⚠️ Error en búsqueda long-term: {e}")
        
        # Ordenar por score descendente
        results.sort(key=lambda x: x[2], reverse=True)
        return results[:k]
    
    def refine_prompt_based_on_feedback(self, old_prompt: str, feedback: Dict[str, Any]) -> str:
        """
        Refinar prompt basado en feedback.
        Igual que la implementación anterior pero mejorada.
        """
        issues = feedback.get("issues") or []
        reason = feedback.get("reason", "")
        
        refined = old_prompt.strip()
        
        # Regla 1: Issues específicas
        if issues:
            refined += "\n\n# Fix the following issues: " + ", ".join(issues)
        
        # Regla 2: Reasoning específico
        if reason:
            refined += f"\n\n# Feedback: {reason}"
        
        # Regla 3: Estilo deseado
        desired_style = feedback.get("desired_style")
        if desired_style:
            refined += f"\n\n# Response style: {desired_style}"
        
        # Regla 4: Estructura si es muy básico
        if len(refined) < 100:
            refined += "\n\n# Output format: Provide structured response with clear examples and actionable steps."
        
        return refined
    
    def get_stats(self) -> Dict[str, Any]:
        """Estadísticas del sistema híbrido."""
        return {
            **self.stats,
            "working_memory_size": len(self.working_buffer),
            "working_memory_capacity": self.working_memory_size,
            "longterm_strategies": self._count_longterm_strategies(),
            "frequency_cache_size": len(self.frequency_cache)
        }
    
    def _count_longterm_strategies(self) -> int:
        """Contar estrategias en long-term memory."""
        try:
            result = self.qdrant_client.count(collection_name=self.collection_name)
            return result.count
        except Exception:
            return 0
    
    def clear_working_memory(self):
        """Limpiar working memory manteniendo long-term."""
        self.working_index = faiss.IndexFlatIP(self.embedding_dim)
        self.working_buffer.clear()
        self.working_metadata.clear()
        print("🗑️ Working memory limpiada")
    
    def backup_to_longterm(self):
        """Respaldar toda la working memory a long-term."""
        promoted_count = 0
        for strategy in self.working_buffer:
            if strategy.average_score >= 0.6:  # Threshold más bajo para backup
                self._promote_to_longterm(strategy)
                promoted_count += 1
        
        print(f"💾 Backup completado: {promoted_count} estrategias promovidas")
        return promoted_count