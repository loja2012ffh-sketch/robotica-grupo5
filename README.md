# robotica-grupoNN — UFACTORY Lite 6

Projeto do grupo NN para Robótica (02000537), 2026/2027. O pacote `lite6/` é o código
dos trabalhos (LW0–LW4 e Desafio Final); `scripts/` tem um script por experiência;
`tests/` tem os testes unitários, que não precisam de robô.

Todos os parâmetros (IP, home, modo reduzido, fronteira do TCP, carga) estão em
`config/robot.yaml`. Nenhum ficheiro Python tem o IP do robô.

## 1. Recriar o ambiente (a partir do zero)

Python ≥ 3.10. Windows, PowerShell:

```powershell
python -m venv $env:USERPROFILE\venvs\robotica
& $env:USERPROFILE\venvs\robotica\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS: `python3 -m venv ~/venvs/robotica && source ~/venvs/robotica/bin/activate`
e depois o mesmo `pip install -r requirements.txt`.

No VS Code / PyCharm, apontar o interpretador para `venvs/robotica`.

## 2. Testes unitários (sem robô)

```powershell
python -m pytest tests -v
```

Verificam a ordem da sequência de ativação, que o modo reduzido vem do ficheiro de
configuração e é confirmado, que um código ≠ 0 levanta `RobotError`, que a sessão recusa
arrancar sem modo reduzido ou com sensibilidade de colisão abaixo do mínimo, e que não
há IPs nem escritas da sensibilidade de colisão no código (T03, T04, T08–T10).

## 3. Simulador de firmware (antes do robô)

```powershell
docker pull danielwang123321/uf-ubuntu-docker
docker run -it --name uf_software -p 18333:18333 -p 502:502 -p 503:503 -p 504:504 -p 30000:30000 -p 30001:30001 -p 30002:30002 -p 30003:30003 danielwang123321/uf-ubuntu-docker
```

Dentro do contentor, arrancar o firmware com o perfil Lite 6 (argumentos `6 9`, ver o
artigo da UFACTORY "How to install UFACTORY Studio in Docker"). Studio em
<http://127.0.0.1:18333>. Todos os scripts aceitam `--sim`, que usa `127.0.0.1`.

## 4. Scripts

Cada script começa com `safe_session()` (`lite6/session.py`): limpa erros, aplica e
confirma o modo reduzido (54 °/s, 150 mm/s, fronteira do TCP), define a carga do TCP,
ativa o movimento, modo 0, estado 0. Os resultados ficam em `logs/`.

| Script | O que faz |
|---|---|
| `scripts/ex1_read_state.py` | LW0 §5.1-1: ângulos e pose antes/depois de mover em modo manual |
| `scripts/ex2_joint_ranges.py` | §5.1-2: gamas de junta do controlador vs. especificação |
| `scripts/ex3_home_spread.py` | §5.1-3: home a partir de 3 partidas, dispersão |
| `scripts/ex4_move_z.py` | §5.1-4: +50 mm em z com `set_position` e regresso |
| `scripts/ex5_gripper.py` | §5.1-5: abrir/fechar/parar a garra |
| `scripts/example_2001_move_joint_lite6.py` | exemplo `xarm6/2001-move_joint` adaptado ao Lite 6 |
| `scripts/log_joints.py` | §7-5: 30 s de ângulos em modo manual, gráfico e cadência |
| `scripts/run_requirement_tests.py` | LW0 parte 2 D.3: testes T01–T07, T10 dos requisitos |
| `scripts/test8_fk_compare.py` | teste 8: `get_forward_kinematics()` vs. tf2 |

```powershell
python scripts/run_requirement_tests.py --sim
python scripts/log_joints.py
```

No robô: modo reduzido, um membro na paragem de emergência, nada corre no robô sem ter
corrido no simulador e sido mostrado ao docente.

O exemplo `common/0002-get_property` do SDK corre sem alterações (só lê):
`python <SDK>/example/wrapper/common/0002-get_property.py <ip>`.

## 5. Entregas

Cada entrega é uma etiqueta git:

```powershell
git tag delivery-1
git push origin main --tags
```
