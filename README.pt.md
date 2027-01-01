# PointCloud: reconstrução 3D a partir de vídeo

[English](README.md) | **Português**

Projeto que transforma um vídeo numa **nuvem de pontos 3D** e a mostra no browser, a construir-se ao longo do percurso da câmara.

## Finalidade

Este projeto foi feito **apenas para fins de aprendizagem**: perceber como se obtêm posições e distâncias a partir de imagens. Não serve para medições rigorosas.

Era possível usar bibliotecas com inteligência artificial ou outras ferramentas prontas. Escolhi geometria clássica, com **OpenCV** e **NumPy**, para compreender cada passo do processo.

## Como funciona

1. Lê os frames do vídeo.
2. Segue os mesmos detalhes de uns frames para os outros.
3. Calcula como a câmara se moveu.
4. Calcula a distância dos pontos por triangulação.
5. Mostra o resultado em 3D com **Three.js**.

Quando não é possível medir a profundidade (por exemplo, se a câmara só rodou), mostra uma versão **aproximada**, em que o relevo é estimado. Mesmo na versão medida, alguns buracos pequenos são preenchidos com pontos estimados.

## Funcionalidades

- **Automático:** usa o vídeo mais recente da pasta `Videos` (pela data de modificação) e o cenário vai aparecendo enquanto é construído.
- **Duas vistas:** mapa (de fora, com o percurso e a câmara) e pelos olhos (na primeira pessoa).
- **Imagem do vídeo** no topo, a acompanhar o percurso.
- **Preenchimento de buracos:** depois da primeira volta, faz mais passagens. No total são até seis, e a última estima os buracos pequenos.
- **Céu:** aparece como uma cúpula distante na vista pelos olhos, sem distância medida.
- **Vídeo 360:** reconhecido automaticamente se for equiretangular (largura igual ao dobro da altura).

## Estrutura

| Ficheiro ou pasta | Função |
|---|---|
| `app.py` | Arranque da aplicação |
| `pointcloud/aplicacao.py` | Vigia a pasta `Videos` e coordena tudo |
| `pointcloud/reconstrucao.py` | Percorre o vídeo e calcula a posição da câmara |
| `pointcloud/seguimento.py` | Seguimento de pontos entre frames |
| `pointcloud/geometria.py` | Cálculos de geometria e triangulação |
| `pointcloud/pontos.py` | Cria, preenche e limpa os pontos |
| `pointcloud/ceu.py` | Deteta e guarda o céu |
| `pointcloud/video.py` | Leitura de vídeos, incluindo 360 |
| `pointcloud/aproximado.py` | Versão de recurso, com relevo estimado |
| `pointcloud/publicacao.py` | Grava os resultados para a página |
| `pointcloud/servidor.py` | Servidor local e avisos à página |
| `testes/` | Testes automáticos |
| `cenario.html` | Visualizador 3D |
| `requirements.txt` | Bibliotecas Python necessárias |
| `Iniciar.bat` | Arranque automático no Windows |
| `Videos/` | Vídeos de entrada (criada automaticamente se não existir) |
| `saida/` | Resultados temporários (apagados em cada arranque) |

O ficheiro `.gitignore` deve excluir `.venv/`, `__pycache__/`, `saida/` e `Videos/`, para o Git não guardar ficheiros temporários nem vídeos pesados.

## Requisitos

- Python 3
- Ligação à internet (instalação inicial e carregamento do Three.js)
- Um browser com WebGL

## Como executar

Coloca um vídeo (`.mov`, `.mp4`, `.m4v` ou `.avi`) na pasta `Videos`. Depois escolhe uma das formas.

### Windows, automático

Faz duplo clique em `Iniciar.bat`, ou escreve no terminal:

```
.\Iniciar.bat
```

### Windows, manual

A instalação só é necessária na primeira vez:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Para executar:

```
.venv\Scripts\python app.py
```

### macOS ou Linux (no macOS não foi testado)

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

O browser abre sozinho. Para terminar, carrega em **Ctrl+C** no terminal.

## Testes

Na pasta do projeto:

```
.venv\Scripts\python -m unittest discover -s testes -t .
```

Em macOS ou Linux, usa `.venv/bin/python`.

## Controlos

| Controlo | Função |
|---|---|
| Arrastar | Rodar o mapa ou virar a cabeça |
| Roda do rato | Aproximar (mapa) ou andar (pelos olhos) |
| Espaço | Parar ou continuar |
| Ver pelos olhos / Ver mapa | Mudar de vista |
| Barra de posição | Saltar para um ponto do percurso |
| Recomeçar | Voltar ao início |
| Olhar para trás / Olhar em frente | Mudar a direção do olhar |
| Velocidade | Rapidez do percurso |
| Pausar melhoria | Parar o preenchimento de buracos |
| Lente | Ajustar ao campo de visão da câmara e reconstruir |
| Agrupar pontos / Pontos | Densidade e tamanho dos pontos |
| Sombras | Clarear zonas escuras |

## Problemas comuns

| Problema | O que fazer |
|---|---|
| `No module named 'cv2'` ou `.venv` não é reconhecido | Recriar o ambiente (comandos abaixo) |
| Mensagem a pedir um vídeo | Colocar um vídeo na pasta `Videos` |
| Aparece "Aproximado" | Filmar a deslocar a câmara, com boa luz e textura |
| Cenário torto ou esticado | Experimentar outra opção no menu **Lente** |
| Browser lento | Aumentar **Agrupar pontos** |

Para recriar o ambiente no Windows:

```
python -m venv --clear .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Dicas de filmagem

- Anda devagar, sem rotações bruscas. A câmara tem de se deslocar, não apenas rodar.
- Filma com boa luz e em sítios com textura.
- Usa um vídeo contínuo, sem cortes.

## Limitações

- A escala não é real: as distâncias não estão em metros.
- O erro acumula-se em percursos longos, e o cenário pode entortar.
- Céu, água, vidros, paredes lisas e objetos em movimento são difíceis de captar.
- Lentes muito abertas distorcem o resultado.