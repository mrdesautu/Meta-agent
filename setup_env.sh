#!/bin/bash
# Configuración de API keys para el MetaAgent
# 
# INSTRUCCIONES:
# 1. Edita este archivo y añade tu API key real
# 2. Ejecuta: source setup_env.sh
# 3. Luego ejecuta: python3 example_real_llm.py

# OpenAI API Key (obtén una en: https://platform.openai.com/api-keys)
export OPENAI_API_KEY="sk-proj-REEMPLAZA-CON-TU-CLAVE-AQUI"

# Opcional: Anthropic API Key (para Claude)
# export ANTHROPIC_API_KEY="sk-ant-REEMPLAZA-CON-TU-CLAVE-AQUI"

echo "✅ Variables de entorno configuradas"
echo "🔑 OPENAI_API_KEY: ${OPENAI_API_KEY:0:10}..."

# Verificar que la clave no sea la de ejemplo
if [[ "$OPENAI_API_KEY" == "sk-proj-REEMPLAZA-CON-TU-CLAVE-AQUI" ]]; then
    echo "❌ DEBES EDITAR setup_env.sh con tu API key real!"
    echo "📖 Obtén una gratis en: https://platform.openai.com/api-keys"
else
    echo "✅ API key configurada correctamente"
fi