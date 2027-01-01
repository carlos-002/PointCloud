"""Servidor local: ficheiros, avisos à página (Server-Sent Events) e comandos."""
import functools
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Servidor(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        # o browser cancela descargas quando há uma versão mais nova: não é um erro
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Pedidos(SimpleHTTPRequestHandler):
    def __init__(self, *args, publicador, controlos, **kwargs):
        self.publicador, self.controlos = publicador, controlos
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if self.path == "/eventos":
            self.eventos()
        elif self.path.startswith("/pausa?v="):
            pausa = self.controlos.pausa
            pausa.set() if self.path.endswith("1") else pausa.clear()
            self.sem_conteudo()
        elif self.path.startswith("/lente?fov="):
            valor = self.path.split("=", 1)[1]
            if valor in {"0", "65", "85", "105"}:
                self.controlos.fov = int(valor)
                self.controlos.refazer.set()
            self.sem_conteudo()
        else:
            super().do_GET()

    def sem_conteudo(self):
        self.send_response(204)
        self.end_headers()

    def eventos(self):
        """Ligação que fica aberta: a aplicação avisa, a página não precisa de perguntar."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        enviada = None
        try:
            while True:
                versao = self.publicador.esperar(enviada)
                texto = f"data: {versao}\n\n" if versao != enviada else ": ligado\n\n"
                self.wfile.write(texto.encode())
                self.wfile.flush()
                enviada = versao
        except (ConnectionError, OSError):
            pass   # a página foi fechada


def criar_servidor(pasta, publicador, controlos):
    pedidos = functools.partial(Pedidos, directory=str(pasta),
                                publicador=publicador, controlos=controlos)
    return Servidor(("127.0.0.1", 0), pedidos)
