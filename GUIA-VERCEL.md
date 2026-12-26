# JARVIS na Vercel — guia curtinho

A Vercel acorda em 1 ou 2 segundinhos. Não demora 50 segundos igual ao Render.

**A chave só vai na Vercel. Nunca no chat, nunca no GitHub.**

## 1. GitHub novo
1. Entra em https://github.com/new
2. Nome: **jarvis-vercel**. Marca **Private**. Create repository.
3. Toca em "uploading an existing file" e envia **todos** os arquivos deste zip, inclusive a pasta **api**.
   - Importante: a pasta `api` tem que continuar pasta, com o `index.py` dentro dela.
4. Confirmar alterações.

## 2. Vercel
1. Entra em https://vercel.com/new e entra com sua conta do GitHub.
2. Escolhe o repositório **jarvis-vercel** e toca em **Import**.
3. Antes de Deploy, abre **Environment Variables** e adiciona:
   - `GEMINI_API_KEY` = sua chave do Google
   - `APP_TOKEN` = a mesma senha do aplicativo
   - `AI_PROVIDER` = `gemini`
   - `GEMINI_MODEL` = `gemini-2.5-flash-lite`
4. Toca em **Deploy** e espera ficar pronto.
5. Copia o endereço que aparecer, tipo `https://jarvis-vercel.vercel.app`

## 3. No aplicativo
1. Abre o JARVIS, engrenagem de configurações.
2. Endereço do servidor: cola o endereço da Vercel.
3. Token: a mesma senha de sempre.
4. Salva e fala: "Oi, Jarvis".

Se der erro, ele agora mostra o motivo. Manda print do erro pra Muse.
