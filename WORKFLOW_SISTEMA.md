# 🧠 WORKFLOW DEL SISTEMA METAAGENT - MEMORIA HÍBRIDA

## 📋 **Resumen Ejecutivo**

MetaAgent es un sistema de IA que aprende de sus propias conversaciones usando una arquitectura de **memoria híbrida** inspirada en neurociencia cognitiva. Combina:

- **🧠 Working Memory (FAISS)**: Memoria rápida en RAM para estrategias recientes
- **🗃️ Long-term Memory (Qdrant)**: Memoria persistente en disco para estrategias exitosas
- **🎯 Sistema de Promoción**: Migración automática de estrategias exitosas de working → long-term

---

## 🏗️ **ARQUITECTURA DEL SISTEMA**

```
┌─────────────────────────────────────────────────────────┐
│                    METAAGENT                            │
├─────────────────────────────────────────────────────────┤
│  1. USER INPUT → 2. STRATEGY RETRIEVAL → 3. LLM CALL   │
│     ↓                    ↓                    ↓         │
│  4. RESPONSE → 5. SCORING → 6. MEMORY UPDATE           │
└─────────────────────────────────────────────────────────┘

┌─────────────────┐    ┌─────────────────┐    ┌──────────────┐
│ Working Memory  │    │  Long-term      │    │   Scoring    │
│   (FAISS)       │◄──►│   Memory        │    │   System     │
│                 │    │  (Qdrant)       │    │              │
│ • RAM           │    │ • Persistent    │    │ • Auto: 40%  │
│ • 0.1ms         │    │ • 10ms          │    │ • Human: 60% │
│ • Last 100      │    │ • All history   │    │ • Threshold  │
└─────────────────┘    └─────────────────┘    └──────────────┘
```

---

## 🔄 **WORKFLOW DETALLADO**

### **FASE 1: INICIALIZACIÓN**

#### 1.1 **Configuración del Entorno**
```bash
# 1.1.1 Activar entorno virtual
source venv/bin/activate

# 1.1.2 Cargar variables de entorno (.env)
load_dotenv()  # Carga OPENAI_API_KEY

# 1.1.3 Verificar dependencias
- langchain-openai ✓
- qdrant-client ✓  
- faiss-cpu ✓
```

#### 1.2 **Inicialización del AgentSystem**
```python
# 1.2.1 Crear LLM y Embeddings
if OPENAI_API_KEY exists:
    llm = OpenAI(temperature=0.3, max_tokens=300)
    embeddings = OpenAIEmbeddings()  # 1536 dimensiones
else:
    llm = MockLLM()
    embeddings = MockEmbeddings()  # 128 dimensiones

# 1.2.2 Determinar dimensiones automáticamente
embedding_dim = detect_embedding_dimensions(embeddings)

# 1.2.3 Crear MetaAgent con sistema híbrido
agent = MetaAgent(
    llm=llm,
    embeddings=embeddings,
    embedding_dim=embedding_dim
)
```

#### 1.3 **Inicialización de Memoria Híbrida**
```python
# 1.3.1 Working Memory (FAISS)
working_index = faiss.IndexFlatIP(embedding_dim)
working_buffer = deque(maxlen=100)  # Ring buffer

# 1.3.2 Long-term Memory (Qdrant)
qdrant_client = QdrantClient(host="localhost", port=6333)
create_collection_if_not_exists("meta_prompts", embedding_dim)

# 1.3.3 Frequency Cache
frequency_cache = {}  # Para tracking de uso
```

### **FASE 2: INTERACCIÓN USUARIO**

#### 2.1 **Recepción de Input**
```python
# 2.1.1 Usuario ingresa pregunta
user_input = "¿Puedes explicarme qué es la fotosíntesis?"

# 2.1.2 Extraer meta-features
meta_features = {
    "task_type": "explanation",
    "user_goal": "understanding", 
    "input_length": len(user_input),
    "timestamp": time.time()
}
```

#### 2.2 **Búsqueda en Memoria Híbrida**
```python
# 2.2.1 Generar embedding del input
input_embedding = embeddings.embed_query(user_input)

# 2.2.2 Buscar en Working Memory (FAISS) - SÚPER RÁPIDA
working_results = search_working_memory(input_embedding, k=3)
# Tiempo: ~0.1ms

# 2.2.3 Buscar en Long-term Memory (Qdrant) - RÁPIDA
longterm_results = search_longterm_memory(input_embedding, k=3)
# Tiempo: ~10ms

# 2.2.4 Combinar y rankear resultados
combined_results = merge_and_rank(working_results, longterm_results)
```

#### 2.3 **Construcción de Prompt Inteligente**
```python
# 2.3.1 Si hay estrategias similares encontradas
if combined_results:
    best_strategy = combined_results[0]
    source = best_strategy.source  # "working_memory" o "longterm_memory"
    similarity = best_strategy.similarity_score
    
    # 2.3.2 Adaptar estrategia exitosa anterior
    prompt = f"""
    # Estrategia basada en éxito anterior (similarity: {similarity:.2f})
    # Fuente: {source}
    
    {best_strategy.prompt_text}
    
    # Contexto actual:
    {user_input}
    
    # Tarea: Adapta la estrategia exitosa al contexto actual
    """
else:
    # 2.3.3 Usar template por defecto
    prompt = create_default_prompt(user_input, meta_features)
```

### **FASE 3: GENERACIÓN DE RESPUESTA**

#### 3.1 **Llamada al LLM**
```python
# 3.1.1 Enviar prompt al LLM
if hasattr(llm, "invoke"):
    response = llm.invoke(prompt)  # Nuevo protocolo LangChain
elif callable(llm):
    response = llm(prompt)  # Protocolo legacy
else:
    response = llm.generate([prompt])  # Fallback

# 3.1.2 Extraer texto de respuesta
response_text = extract_response_text(response)
```

#### 3.2 **Scoring Automático**
```python
# 3.2.1 Heurísticas automáticas
auto_score = calculate_automatic_score(
    response=response_text,
    expected=None,  # Opcional
    criteria={
        "length": len(response_text) > 50,
        "structure": has_numbered_points(response_text),
        "completeness": ends_properly(response_text)
    }
)
# Resultado: 0.0 - 1.0
```

### **FASE 4: EVALUACIÓN HUMANA**

#### 4.1 **Solicitar Calificación**
```python
# 4.1.1 Mostrar respuesta al usuario
print(f"🤖 Agente: {response_text}")
print(f"📊 Score automático: {auto_score}")

# 4.1.2 Pedir feedback humano
while True:
    rating_input = input("Tu calificación (1-5, o 'skip'): ")
    if rating_input == 'skip':
        human_rating = None
        break
    elif rating_input.isdigit() and 1 <= int(rating_input) <= 5:
        human_rating = int(rating_input)
        break
    else:
        print("❌ Por favor ingresa un número válido")
```

#### 4.2 **Scoring Híbrido**
```python
# 4.2.1 Combinar scores (40% auto + 60% humano)
if human_rating is not None:
    human_score = human_rating / 5.0  # Normalizar a [0,1]
    hybrid_score = (auto_score * 0.4) + (human_score * 0.6)
else:
    hybrid_score = auto_score

# 4.2.2 Mostrar resultado
print(f"📈 Score híbrido: {hybrid_score:.2f}")
```

### **FASE 5: ACTUALIZACIÓN DE MEMORIA**

#### 5.1 **Crear Estrategia**
```python
# 5.1.1 Crear objeto PromptStrategy
strategy = PromptStrategy(
    prompt_text=prompt,
    metadata={
        "user_input": user_input,
        "response": response_text,
        "task_type": meta_features["task_type"],
        "timestamp": time.time()
    },
    embedding=input_embedding,
    success_scores=[hybrid_score]
)
```

#### 5.2 **Añadir a Working Memory (SIEMPRE)**
```python
# 5.2.1 Añadir a FAISS (súper rápido)
working_index.add(np.array([input_embedding]))
working_buffer.append(strategy)

# 5.2.2 Si buffer está lleno, remover más antiguo
if len(working_buffer) > 100:
    oldest_strategy = working_buffer.popleft()
    # El índice FAISS se mantiene fijo en tamaño
```

#### 5.3 **Decisión de Promoción a Long-term**
```python
# 5.3.1 Criterios de promoción
should_promote = (
    hybrid_score >= 0.8 or  # Score alto
    len(strategy.success_scores) >= 2 and strategy.average_score >= 0.75 or  # Consistente
    frequency_cache.get(hash(prompt), 0) >= 5  # Muy usado
)

# 5.3.2 Si cumple criterios, promover
if should_promote:
    promote_to_longterm(strategy)
    print("🎯 Estrategia promovida a long-term")
```

#### 5.4 **Promoción a Long-term Memory**
```python
# 5.4.1 Crear punto en Qdrant
point = PointStruct(
    id=str(uuid.uuid4()),
    vector=input_embedding,
    payload={
        "prompt_text": strategy.prompt_text,
        "metadata": strategy.metadata,
        "average_score": strategy.average_score,
        "usage_count": strategy.usage_count
    }
)

# 5.4.2 Insertar en Qdrant (persistente)
qdrant_client.upsert(
    collection_name="meta_prompts",
    points=[point]
)

# 5.4.3 Actualizar estadísticas
stats["promotions_to_longterm"] += 1
```

#### 5.5 **Actualizar Frequency Cache**
```python
# 5.5.1 Incrementar contador de uso
strategy_hash = hash(prompt)
frequency_cache[strategy_hash] = frequency_cache.get(strategy_hash, 0) + 1

# 5.5.2 Actualizar estadísticas globales
stats["total_strategies"] += 1
stats["successful_interactions"] += 1 if hybrid_score >= 0.6 else 0
```

### **FASE 6: PERSISTENCIA Y LOGGING**

#### 6.1 **Guardar Sesión**
```python
# 6.1.1 Actualizar historial de conversación
session_data["conversation_history"].append({
    "user_input": user_input,
    "agent_response": response_text,
    "hybrid_score": hybrid_score,
    "timestamp": time.time()
})

# 6.1.2 Guardar en JSON cada 5 interacciones
if interaction_count % 5 == 0:
    with open("chat_session.json", "w") as f:
        json.dump(session_data, f, indent=2)
```

#### 6.2 **Logging y Métricas**
```python
# 6.2.1 Log de memoria híbrida
memory_stats = {
    "working_memory_size": len(working_buffer),
    "longterm_memory_size": get_longterm_count(),
    "working_hits": stats["working_memory_hits"],
    "longterm_hits": stats["longterm_memory_hits"],
    "promotions": stats["promotions_to_longterm"]
}

# 6.2.2 Log de performance
print(f"💾 Working: {memory_stats['working_memory_size']}/100")
print(f"🗃️ Long-term: {memory_stats['longterm_memory_size']} estrategias")
```

---

## 🎯 **CASOS DE USO DETALLADOS**

### **Caso 1: Primera Interacción (Sin Historia)**
```
1. Usuario: "¿Qué es la fotosíntesis?"
2. Búsqueda memoria → Sin resultados (memoria vacía)
3. Prompt default → LLM genera explicación básica
4. Score automático: 0.85
5. Rating humano: 4/5
6. Score híbrido: (0.85 × 0.4) + (0.8 × 0.6) = 0.82
7. Añadir a working memory ✓
8. Promover a long-term (score > 0.8) ✓
```

### **Caso 2: Consulta Similar (Con Historia)**
```
1. Usuario: "Explícame la respiración celular"
2. Búsqueda memoria → Encuentra estrategia de "fotosíntesis" (similarity: 0.75)
3. Prompt adaptado → "Basándome en explicación exitosa anterior..."
4. LLM genera respuesta mejorada usando estrategia similar
5. Score automático: 0.90
6. Rating humano: 5/5  
7. Score híbrido: (0.90 × 0.4) + (1.0 × 0.6) = 0.96
8. Refuerza estrategia existente en long-term ✓
```

### **Caso 3: Estrategia Frecuente**
```
1. Usuario: "¿Cómo funciona la mitosis?" (5ta vez pregunta similar)
2. Búsqueda memoria → Alta similarity + alta frecuencia
3. Estrategia optimizada → Respuesta muy personalizada
4. Auto-promoción por frecuencia ✓
5. Cache optimizado para respuestas futuras ✓
```

---

## 🔧 **COMANDOS DEL SISTEMA**

### **Comandos de Memoria**
```bash
/memory          # Ver estado de memoria híbrida
/backup          # Forzar backup working → long-term  
/stats           # Estadísticas detalladas
```

### **Comandos de Sesión**
```bash
/save            # Guardar sesión manualmente
/load            # Cargar sesión anterior
/clear           # Limpiar historial
/history         # Ver conversaciones recientes
```

### **Comandos de Sistema**
```bash
/help            # Mostrar ayuda completa
/exit            # Salir y guardar automáticamente
```

---

## 📊 **MÉTRICAS Y KPIs**

### **Métricas de Memoria**
- **Working Memory Hit Rate**: % de consultas resueltas desde working memory
- **Long-term Memory Hit Rate**: % de consultas resueltas desde long-term
- **Promotion Rate**: % de estrategias promovidas a long-term
- **Memory Efficiency**: Ratio working hits / total searches

### **Métricas de Calidad**
- **Average Hybrid Score**: Score promedio de todas las interacciones
- **Human vs Auto Correlation**: Correlación entre scoring automático y humano
- **Improvement Rate**: Mejora de scores a lo largo del tiempo

### **Métricas de Performance**
- **Response Time**: Tiempo promedio de generación de respuesta
- **Memory Search Time**: Tiempo de búsqueda en memoria híbrida
- **Session Persistence**: Éxito de guardado/carga de sesiones

---

## 🚀 **VENTAJAS DEL SISTEMA**

### **1. Aprendizaje Continuo**
- ✅ Cada interacción mejora el sistema
- ✅ Estrategias exitosas se reutilizan automáticamente
- ✅ Feedback humano mejora la calidad

### **2. Performance Optimizada**
- ✅ Working memory súper rápida (0.1ms)
- ✅ Long-term memory persistente pero eficiente (10ms)
- ✅ Búsqueda híbrida inteligente

### **3. Escalabilidad**
- ✅ Working memory con límite fijo (100 estrategias)
- ✅ Long-term memory crece indefinidamente
- ✅ Docker para deployment distribuido

### **4. Robustez**
- ✅ Fallback automático entre memorias
- ✅ Recuperación ante fallos
- ✅ Persistencia de datos garantizada

---

## 🔮 **PRÓXIMAS FASES**

### **Fase 2.2: Sistema de Embeddings Robusto**
- Múltiples modelos de embedding
- Metadata indexing avanzado
- Búsqueda semántica híbrida

### **Fase 2.3: Versionado de Estrategias**
- Control de versiones de prompts
- A/B testing automático
- Rollback inteligente

### **Fase 3: Auto-refinamiento Avanzado**
- Refinamiento automático basado en feedback
- Generación de prompts evolutivos
- Meta-meta-learning

---

## 🛠️ **TROUBLESHOOTING**

### **Error: Dimensiones Incompatibles**
```
Error: expected dim: 128, got 1536
Solución: Eliminar collection y recrear con dimensiones correctas
```

### **Error: API Key Missing**
```
Error: OPENAI_API_KEY not set  
Solución: Configurar en .env o export OPENAI_API_KEY="tu-key"
```

### **Error: Qdrant Connection Failed**
```
Error: Connection refused
Solución: docker run -p 6333:6333 qdrant/qdrant
```

---

## 📚 **CONCLUSIÓN**

El sistema MetaAgent representa una evolución significativa en IA conversacional:

1. **🧠 Memoria Híbrida**: Combina velocidad (working) con persistencia (long-term)
2. **🎯 Aprendizaje Continuo**: Cada conversación mejora el sistema
3. **👤 Feedback Humano**: Incorpora calificación humana en el loop de aprendizaje
4. **🚀 Escalabilidad**: Arquitectura diseñada para producción

El workflow detallado muestra cómo cada paso contribuye al objetivo final: **un agente que genuinamente aprende y mejora de sus propias experiencias**.