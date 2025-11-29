import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import time

# ======================================================
# MÉTODOS NUMÉRICOS COMPLETOS (Gauss, Pivot., LU, Cholesky, Jacobi, Gauss–Seidel)
# Implementações retornam:
# - métodos diretos: (x, tempo_em_segundos)
# - métodos iterativos: (x, tempo_em_segundos, iters, convergiu_bool)
# ======================================================

def gauss_elimination(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    start = time.time()

    for i in range(n):
        if abs(A[i][i]) < 1e-18:
            raise ValueError("Pivô zero — tente pivotamento parcial.")
        for j in range(i+1, n):
            factor = A[j][i] / A[i][i]
            A[j] -= factor * A[i]
            b[j] -= factor * b[i]

    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        denom = A[i][i]
        if abs(denom) < 1e-18:
            raise ValueError("Divisão por zero na retro-substituição.")
        x[i] = (b[i] - np.dot(A[i][i+1:], x[i+1:])) / denom

    return x, time.time() - start


def gauss_partial(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    start = time.time()

    for i in range(n):
        p = np.argmax(np.abs(A[i:, i])) + i
        if abs(A[p, i]) < 1e-18:
            raise ValueError("Pivô zero após busca — matriz singular ou precisa de pivotamento completo.")
        if p != i:
            A[[i, p]] = A[[p, i]]
            b[[i, p]] = b[[p, i]]

        for j in range(i+1, n):
            factor = A[j][i] / A[i][i]
            A[j] -= factor * A[i]
            b[j] -= factor * b[i]

    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i][i+1:], x[i+1:])) / A[i][i]

    return x, time.time() - start


def gauss_full(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    start = time.time()
    col = np.arange(n)

    for i in range(n):
        sub = np.abs(A[i:, i:])
        if sub.size == 0:
            break
        idx = np.argmax(sub)
        p = np.unravel_index(idx, sub.shape)
        p = (p[0] + i, p[1] + i)

        # CORREÇÃO: acessar elemento escalar
        if abs(A[p[0], p[1]]) < 1e-18:
            raise ValueError("Pivô zero no pivotamento completo — matriz possivelmente singular.")

        # trocar linhas
        if p[0] != i:
            A[[i, p[0]]] = A[[p[0], i]]
            b[[i, p[0]]] = b[[p[0], i]]
        # trocar colunas (acompanhar permutação de colunas)
        if p[1] != i:
            A[:, [i, p[1]]] = A[:, [p[1], i]]
            col[[i, p[1]]] = col[[p[1], i]]

        for j in range(i+1, n):
            factor = A[j][i] / A[i][i]
            A[j] -= factor * A[i]
            b[j] -= factor * b[i]

    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (b[i] - np.dot(A[i][i+1:], x[i+1:])) / A[i][i]

    final = np.zeros(n)
    for i in range(n):
        final[col[i]] = x[i]

    return final, time.time() - start


def fatoracao_LU(A, b):
    A = A.astype(float).copy()
    n = len(b)
    L = np.eye(n)
    U = A.copy()
    start = time.time()

    for i in range(n):
        if abs(U[i][i]) < 1e-18:
            raise ValueError("Pivô zero — LU não aplicável (sem pivotamento).")
        for j in range(i+1, n):
            factor = U[j][i] / U[i][i]
            L[j][i] = factor
            U[j] -= factor * U[i]

    # resolução Ly = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - np.dot(L[i][:i], y[:i])

    # resolução Ux = y
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - np.dot(U[i][i+1:], x[i+1:])) / U[i][i]

    return x, time.time() - start


def cholesky(A, b):
    A = A.astype(float).copy()
    n = len(b)
    L = np.zeros((n, n))
    start = time.time()

    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                if val <= 0:
                    raise ValueError("Matriz não é positiva definida — Cholesky não aplicável.")
                L[i][j] = np.sqrt(val)
            else:
                if abs(L[j][j]) < 1e-18:
                    raise ValueError("Elemento L[j][j] zero durante Cholesky.")
                L[i][j] = (A[i][j] - s) / L[j][j]

    # resolver Ly = b
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i][:i], y[:i])) / L[i][i]

    # resolver L^T x = y
    x = np.zeros(n)
    LT = L.T
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - np.dot(LT[i][i+1:], x[i+1:])) / LT[i][i]

    return x, time.time() - start


def jacobi(A, b, tol=1e-8, max_iter=1000):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    x = np.zeros(n)
    start = time.time()

    for k in range(1, max_iter + 1):
        x_new = np.zeros(n)
        for i in range(n):
            denom = A[i][i]
            if abs(denom) < 1e-18:
                raise ValueError("Zero na diagonal — Jacobi não aplicável.")
            s = np.dot(A[i][:i], x[:i]) + np.dot(A[i][i+1:], x[i+1:])
            x_new[i] = (b[i] - s) / denom
        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            return x_new, time.time() - start, k, True
        x = x_new

    return x, time.time() - start, max_iter, False


def gauss_seidel(A, b, tol=1e-8, max_iter=1000):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    x = np.zeros(n)
    start = time.time()

    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            denom = A[i][i]
            if abs(denom) < 1e-18:
                raise ValueError("Zero na diagonal — Gauss–Seidel não aplicável.")
            s1 = np.dot(A[i][:i], x[:i])
            s2 = np.dot(A[i][i+1:], x_old[i+1:])
            x[i] = (b[i] - s1 - s2) / denom
        if np.linalg.norm(x - x_old, ord=np.inf) < tol:
            return x, time.time() - start, k, True

    return x, time.time() - start, max_iter, False


# ======================================================
# FUNÇÕES DE SUPORTE E TESTES
# ======================================================

def parse_input_text(text):
    """
    Formato esperado no Text input / arquivo:
    Linha 1: n  (ordem da matriz)
    Próximas n linhas: linhas da matriz A (n valores por linha)
    Próxima linha: vetor b (n valores)

    Exemplo:
    3
    4 1 2
    3 5 1
    1 1 3
    4 7 3
    """
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("Entrada muito curta.")
    n = int(lines[0])
    if len(lines) < n + 2:
        raise ValueError(f"Esperado pelo menos {n+2} linhas na entrada (n, n linhas de A, 1 linha b).")
    A = np.array([list(map(float, lines[i+1].split())) for i in range(n)])
    if A.shape != (n, n):
        raise ValueError(f"Matriz A deve ser {n}x{n}.")
    b = np.array(list(map(float, lines[n+1].split())))
    if b.shape[0] != n:
        raise ValueError("Vetor b deve ter tamanho n.")
    return A, b


def run_self_tests():
    tests = []
    # Test 1: sistema simples
    A1 = np.array([[4.0, 1.0], [1.0, 3.0]])
    b1 = np.array([1.0, 2.0])
    tests.append((A1, b1, "Simple 2x2"))

    # Test 2: 3x3
    A2 = np.array([[4.0, 1.0, 2.0], [3.0, 5.0, 1.0], [1.0, 1.0, 3.0]])
    b2 = np.array([4.0, 7.0, 3.0])
    tests.append((A2, b2, "3x3"))

    results = []
    for A, b, name in tests:
        try:
            xg, tg = gauss_partial(A, b)
            xl, tl = fatoracao_LU(A, b)
            xc, tc = cholesky(A, b) if np.allclose(A, A.T) else (None, None)
            xj, tj, ij, cj = jacobi(A, b, tol=1e-10, max_iter=1000)
            xgs, tgs, igs, cgs = gauss_seidel(A, b, tol=1e-10, max_iter=1000)

            results.append((name, xg, xl, xc, (xj, ij, cj), (xgs, igs, cgs)))
        except Exception as e:
            results.append((name, f"Erro: {e}"))
    return results


# ======================================================
# INTERFACE TKINTER
# ======================================================

root = tk.Tk()
root.title("Métodos Numéricos — Sistemas Lineares")

frame_top = tk.Frame(root, padx=8, pady=8)
frame_top.pack(fill=tk.X)

label = tk.Label(frame_top, text="Sistema Linear — Métodos Numéricos", font=("Arial", 14))
label.pack(side=tk.LEFT)

btn_tests = tk.Button(frame_top, text="Rodar testes rápidos", command=lambda: messagebox.showinfo("Testes", str(run_self_tests())))
btn_tests.pack(side=tk.RIGHT)

frame_input = tk.Frame(root, padx=8, pady=4)
frame_input.pack(fill=tk.BOTH)

btn_file = tk.Button(frame_input, text="Carregar Arquivo (.txt)", command=lambda: carregar_arquivo())
btn_file.grid(row=0, column=0, sticky='w')

# botão para carregar A e b separados
btn_file_sep = tk.Button(frame_input, text="Carregar A e b separados", command=lambda: carregar_arquivos_separados())
btn_file_sep.grid(row=0, column=1, sticky='w', padx=6)

entrada_text = tk.Text(frame_input, height=12, width=70)
entrada_text.grid(row=1, column=0, columnspan=6, pady=6)

# Método
frame_opts = tk.Frame(root, padx=8, pady=4)
frame_opts.pack(fill=tk.X)

metodo_var = tk.StringVar(value="Gauss")
metodos = ["Gauss", "Pivotamento Parcial", "Pivotamento Completo", "LU", "Cholesky", "Jacobi", "Gauss–Seidel"]
menu = tk.OptionMenu(frame_opts, metodo_var, *metodos)
menu.grid(row=0, column=0, padx=4, pady=2)

# Parâmetros para iterativos
lbl_tol = tk.Label(frame_opts, text="Tolerância:")
lbl_tol.grid(row=0, column=1)
tol_entry = tk.Entry(frame_opts, width=10)
tol_entry.insert(0, "1e-8")
tol_entry.grid(row=0, column=2)

lbl_iter = tk.Label(frame_opts, text="Máx iterações:")
lbl_iter.grid(row=0, column=3)
iter_entry = tk.Entry(frame_opts, width=8)
iter_entry.insert(0, "1000")
iter_entry.grid(row=0, column=4)

btn_resolver = tk.Button(frame_opts, text="Resolver", command=lambda: resolver())
btn_resolver.grid(row=0, column=5, padx=8)

# Resultado
frame_res = tk.Frame(root, padx=8, pady=8)
frame_res.pack(fill=tk.BOTH)

resultado = tk.StringVar()
label_res = tk.Label(frame_res, textvariable=resultado, justify=tk.LEFT, font=("Courier", 11), bg="#f0f0f0", anchor='w')
label_res.pack(fill=tk.BOTH)

# Funções de interface (definidas após elementos para capturar widgets)

def carregar_arquivo():
    caminho = filedialog.askopenfilename(filetypes=[("Text files", "*.txt")])
    if caminho:
        with open(caminho, 'r') as f:
            conteudo = f.read()
        entrada_text.delete("1.0", tk.END)
        entrada_text.insert(tk.END, conteudo)


def carregar_arquivos_separados():
    caminhoA = filedialog.askopenfilename(title="Abrir arquivo da matriz A", filetypes=[("Text files", "*.txt")])
    if not caminhoA:
        return
    caminhob = filedialog.askopenfilename(title="Abrir arquivo do vetor b", filetypes=[("Text files", "*.txt")])
    if not caminhob:
        return

    with open(caminhoA, 'r') as f:
        linesA = [ln for ln in f.read().strip().splitlines() if ln.strip()]
    with open(caminhob, 'r') as f:
        lineb = f.read().strip()

    # supõe que os arquivos contêm apenas as linhas da matriz (A) e os valores de b (uma linha com n valores)
    entrada_text.delete("1.0", tk.END)
    n = len(linesA)
    entrada_text.insert(tk.END, f"{n}\n")
    for ln in linesA:
        entrada_text.insert(tk.END, ln.strip() + "\n")
    entrada_text.insert(tk.END, lineb.strip())


def resolver():
    try:
        texto = entrada_text.get("1.0", tk.END)
        A, b = parse_input_text(texto)

        metodo = metodo_var.get()
        # aceitar entrada em notação científica (ex.: 5e-2) — já aceita pelo float()
        tol_txt = tol_entry.get().strip()
        if not tol_txt:
            tol = 1e-8
        else:
            # permitir formas como "5*10^-2" convertendo com replace
            tol_parsed = tol_txt.replace(" ", "").replace("**", "^").replace("^", "**")
            # trata "5*10^-2" -> "5*10**-2" para eval seguro limitado
            tol_parsed = tol_parsed.replace("10^-", "10**-")
            try:
                tol = float(tol_parsed)
            except:
                # última tentativa: avaliar simples expressão matemática com 10**-2
                try:
                    tol = float(eval(tol_parsed, {"__builtins__": None}, {"10":10}))
                except:
                    tol = 1e-8

        max_it = int(iter_entry.get()) if iter_entry.get().strip() else 1000

        info = ""
        if metodo == "Gauss":
            x, t = gauss_elimination(A, b)
            info = f"Solução: {np.array2string(x, precision=8, separator=', ')}\nTempo: {t:.6f}s"
        elif metodo == "Pivotamento Parcial":
            x, t = gauss_partial(A, b)
            info = f"Solução: {np.array2string(x, precision=8, separator=', ')}\nTempo: {t:.6f}s"
        elif metodo == "Pivotamento Completo":
            x, t = gauss_full(A, b)
            info = f"Solução: {np.array2string(x, precision=8, separator=', ')}\nTempo: {t:.6f}s"
        elif metodo == "LU":
            x, t = fatoracao_LU(A, b)
            info = f"Solução: {np.array2string(x, precision=8, separator=', ')}\nTempo: {t:.6f}s"
        elif metodo == "Cholesky":
            x, t = cholesky(A, b)
            info = f"Solução: {np.array2string(x, precision=8, separator=', ')}\nTempo: {t:.6f}s"
        elif metodo == "Jacobi":
            x, t, iters, conv = jacobi(A, b, tol=tol, max_iter=max_it)
            info = (f"Solução aproximada: {np.array2string(x, precision=8, separator=', ')}\n"
                    f"Iterações: {iters}\nConvergiu: {conv}\nTolerância: {tol}\nTempo: {t:.6f}s")
        elif metodo == "Gauss–Seidel":
            x, t, iters, conv = gauss_seidel(A, b, tol=tol, max_iter=max_it)
            info = (f"Solução aproximada: {np.array2string(x, precision=8, separator=', ')}\n"
                    f"Iterações: {iters}\nConvergiu: {conv}\nTolerância: {tol}\nTempo: {t:.6f}s")
        else:
            raise ValueError("Método inválido.")

        resultado.set(info)

    except Exception as e:
        messagebox.showerror("Erro", str(e))


# Atalho para fechar
root.bind('<Escape>', lambda e: root.destroy())

# Inserir exemplo padrão na entrada para facilitar testes manuais
entrada_text.insert(tk.END, "3\n4 1 2\n3 5 1\n1 1 3\n4 7 3")

# Iniciar GUI
if __name__ == '__main__':
    root.mainloop()
