# robotica-grupo5 — UFACTORY Lite 6

Projeto do grupo 5 para Robótica, 2026/2027.

| Pasta | Conteúdo |
|---|---|
| `lite6/` | pacote Python do grupo (SDK): `safe_session()`, `go_home()`, leitura da configuração |
| `scripts/` | um script por experiência do LW0 (exercícios, `log_joints.py`, testes dos requisitos) |
| `tests/` | testes unitários (pytest), sem robô |
| `config/robot.yaml` | todos os parâmetros da célula: IP, home, modo reduzido, fronteira do TCP, carga |
| `ros2/lite6_kinematics/` | LW1 `forward_kinematics.py` e LW2 parte 1 `inverse_kinematics.py` (método de Newton), os ficheiros do pacote ROS 2 `lite6_kinematics` (contentor `cazevedo/robotica`) |
| `ros2/lite6_ik/` | LW2 parte 2 `inverse_kinematics.py`: cinemática inversa algébrica e seleção de solução, do pacote ROS 2 `lite6_ik` |
| `ros2/lite6_velocity/` | LW3 `velocity_control.py`: controlo de velocidade ao longo de uma circunferência (malha aberta e fechada), do pacote ROS 2 `lite6_velocity` |
| `scripts/lw3/` | LW3: ferramentas de medição (`lw3_regista.py` no contentor; `lw3_metricas.py`, `lw3_parteA.py`, `lw3_verifica_jacobiano.py`, `lw3_simula.py` sem ROS; `lw3_ik_segue.py` para a E.3) |
| `resultados/lw1/` | CSV do `fk_check` (Gazebo e robô) e `dh_medicao/`: medições e scripts da Parte A.2 (tabela DH) |
| `resultados/lw2/` | LW2 parte 1: CSV do `ik_check` (Gazebo, robô, E.2) e do `ik_study` (E.1, E.3, E.4) |
| `resultados/lw2_parte2/` | LW2 parte 2: CSV do `ik_check` (Gazebo, `all`, S1–S4) e do `ik_study` (`count`, `wrist`) |
| `resultados/lw3/` | LW3: registos brutos (`sim_*` Gazebo, `real_*` robô; `tentativas_robo/` as execuções no robô que levaram a `cmd_state` e `delay`) |
| `ros2/lite6_challenge/` | Desafio final (damas): pacote ROS 2 completo `lite6_challenge` — geometria do tabuleiro (FR-02), primitivas P1 deslizar / P2 pegar / P3 remover (FR-03 a FR-06), lei de velocidade (FR-04), regras e jogo (FR-08), registos e paragem (FR-10); parâmetros em `config/challenge.yaml` |
| `ros2/xarm_overrides/` | ficheiros alterados de `xarm_description` e `xarm_controller` para a simulação do desafio (garra Lite, colisões, pega simulada); ver o `README.md` lá dentro |
| `scripts/challenge/` | `grasp_campaign.sh`: campanha de transferências no Gazebo (PR-01, PR-02, PR-07) |

Nenhum ficheiro Python do pacote `lite6/` nem de `scripts/` tem o IP do robô: vem de
`config/robot.yaml`.

Os ficheiros de `ros2/` correm dentro dos pacotes `src/lite6_kinematics`, `src/lite6_ik` e `src/lite6_velocity` do
contentor da cadeira (substituem os modelos): `lab build`, depois
`ros2 run lite6_kinematics fk_node` / `ik_node`, `ros2 run lite6_ik ik_node` ou `ros2 run lite6_velocity vel_node`, e os
verificadores `fk_check` / `ik_check`.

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
