# lite6_challenge — jogo do galo com o UFACTORY Lite 6

Grupo 5 · Robótica 2026/27 · Márcio Rodrigues (2022232404), Miguel Silva (2020224432)

O nó `challenge` executa **um comando por invocação** (por exemplo uma colocação, uma jogada ou o regresso a casa) e termina.
O mesmo comando corre em Gazebo e no robô real.
Tudo o que mexe o braço é planeado e verificado antes de se enviar a primeira amostra.

## 1. Reproduzir do zero

```powershell
.\lab.ps1 shell
```

```bash
lab clean && lab build                     # compila o workspace (inclui lite6_challenge)
python3 -m pytest -q src/lite6_challenge/test   # regras do jogo: 3 testes
ros2 run lite6_challenge challenge_survey  # T-02 offline: IK das 9 casas + 9 lugares de reserva, 81 planos P1
```

### Simulação

Terminal 1:

```bash
lab sim
```

Terminal 2: todos os comandos levam `--ros-args -p use_sim_time:=true`.

```bash
ros2 run lite6_challenge challenge home --ros-args -p use_sim_time:=true
```

### Robô real

1. Copiar a configuração e ajustá-la ao robô:

   ```bash
   cp $(ros2 pkg prefix lite6_challenge)/share/lite6_challenge/config/challenge.yaml ~/shared/challenge/real.yaml
   ```

   No ficheiro copiado:
   - `session.real: true`;
   - os três pontos `board.reference` (r1, r2, r3) medidos no tabuleiro real, em `link_base`, com `challenge where` (FR-02);
   - `board.level: true` (plano do tabuleiro paralelo à base: ignora a inclinação falsa dos pontos tocados à mão);
   - `board.touch_above: 0.005` nos primeiros toques do T-01.
2. Terminal 1, com os serviços da garra e do modo reduzido ligados:

   ```bash
   lab real 192.168.1.xxx extra_robot_api_params_path:=$(ros2 pkg prefix lite6_challenge)/share/lite6_challenge/config/ufactory_services.yaml
   ```

3. Terminal 2, os mesmos comandos da simulação, sem `use_sim_time` e com a configuração do robô:

   ```bash
   ros2 run lite6_challenge challenge home --ros-args -p config:=/home/ros/shared/challenge/real.yaml
   ```

No robô, cada comando que mexe abre primeiro a sessão segura (FR-01, `ufactory.py`):
- limpa erros;
- ativa o modo reduzido (54 °/s, 150 mm/s, caixa de trabalho);
- define a carga da ferramenta;
- põe o braço em modo 1 e estado 0.

## 2. Comandos

| Comando | O que faz |
|---|---|
| `home` | (robô: sessão segura) e casa. Se o TCP estiver em baixo, sobe primeiro na vertical até `h_fly`. |
| `session` | só a sessão segura (FR-01) |
| `place x1 b2` | P1: a marca do lugar de reserva x1 para a casa b2, de casa a casa |
| `game new O [--empty x2,o3]` | jogo novo; o robô joga O. `--empty`: lugares de reserva já vazios. |
| `game show` | tabuleiro, vez e reserva usada |
| `game opponent b2` | valida e regista a jogada do adversário. Se for ilegal, recusa e diz porquê; nada mexe. |
| `game robot [b2]` | o robô joga (vitória > bloqueio > aleatória) ou joga na casa indicada |
| `game turn b2` | T-06: jogada do adversário mais a resposta do robô. Mede o tempo de ciclo, da entrada até casa (PR-06), e escreve q em casa. |
| `gripper open\|close` | garra |
| `goto b2 0.030` | TCP 30 mm acima de b2 (aceita uma casa, um lugar de reserva, um ponto k1..k4 / r1..r3, ou `X,Y` em {B}); fica lá |
| `where` | TCP atual em `link_base` e em {B} |
| `where k1` | T-01: erro do TCP atual face ao ponto previsto k1; acrescenta uma linha a `t01.csv` |
| `touch k1` | T-01: vai de casa a k1, toca (+`touch_above`) e reporta o erro |
| `singular` | T-08 b: movimento em direção ao alinhamento do pulso. Abortado antes de `mu_min` (FR-07), depois casa. |
| `enable` | FR-08: rearma depois de uma paragem |
| `putdown x2` | depois de uma paragem em voo, pousa a marca que ficou na garra em x2 (ou numa casa) |

Parâmetros (`--ros-args -p nome:=valor`):
- `config`: ficheiro de configuração (por omissão o `challenge.yaml` instalado);
- `dry_run`: planeia, verifica e regista, mas não envia nada;
- `log_dir`: pasta dos registos (por omissão `~/shared/challenge/registos`).

### Paragem (FR-08)

Para parar, usar Ctrl+C no terminal do comando, ou noutro terminal:

```bash
ros2 run lite6_challenge challenge_stop
```

O braço fica parado onde está e o tempo até movimento zero fica registado.
A paragem fica **trancada**: no ficheiro `stop.file` e, no robô, também com `set_state(4)`.
Qualquer comando que mexa é recusado até `challenge enable`.

O `challenge_stop` abre-se antes do movimento, noutro terminal: cada ENTER envia a paragem logo
(`ros2 topic pub --once /challenge/stop std_msgs/msg/Empty {}` faz o mesmo, mas demora cerca de 1 s a arrancar).

Se a paragem apanhar uma marca na garra:
- na simulação, um `place` seguinte é recusado;
- usar `putdown <lugar>` para a pousar.

### Abortos (FR-07)

O plano é recusado antes de mexer se:
- sair do alcance ou dos limites das juntas;
- ultrapassar a velocidade das juntas;
- tiver condicionamento μ = |dx| / |J⁺dx| abaixo de `limits.mu_min`.

Durante a execução, uma falha da garra (pega vazia) ou um erro do controlador param o braço e mandam-no para casa.
O tempo de recuperação fica registado.

## 3. Parâmetros principais (`config/challenge.yaml`)

| Chave | Valor | Significado |
|---|---|---|
| `velocity.v_peak / v_descent / v_contact` | 0.10 / 0.03 / 0.005 m/s | trânsito, descida, aproximação final |
| `velocity.accel` | 0.20 m/s² | perfis trapezoidais |
| `heights.h_fly` | 0.070 m | altura de voo sobre o tabuleiro |
| `grasp.h_grasp`, `grasp.gap` | 0.011, 0.005 m | altura da pega; folga da aproximação lenta |
| `tool.length` | 0.0896 m | flange → TCP |
| `board.reference` | r1..r3 | pontos {B} ↔ `link_base` para o ajuste do referencial (FR-02) |
| `board.check_points` | k1..k4 | cruzamentos interiores da grelha, fora do ajuste (T-01) |
| `board.supply` | x1..x5, o1..o4 | lugares de reserva em {B} |
| `limits.qdot_max` | 0.70 rad/s | velocidade máxima por junta |
| `limits.mu_min` | 0.03 m/rad | limiar de condicionamento (FR-07) |
| `singular_test` | b3 → (−0.09, 0), rolo 5° | movimento do T-08 b |
| `session.reduced_mode` | 54 °/s, 150 mm/s | modo reduzido do robô |
| `stop.file`, `game.file` | `~/shared/challenge/` | paragem trancada, estado do jogo |

{B}: origem no centro da casa a1, x para fora (a1 → a3), y para a esquerda do robô (a → c), z para cima.
A casa (i = ficheiro a..c, j = fila 1..3) está em x = (j−1)·0.06, y = (1−i)·0.06.

## 4. Registos e análise

Cada comando escreve em `log_dir`:
- `<carimbo>_<comando>_plan.csv`: amostras planeadas;
- `<carimbo>_<comando>_meas.csv`: juntas medidas e dedo da garra;
- uma linha em `moves.csv` com:
  - início e fim;
  - resultado (done, rejected, stopped in …, recovery …, turn … cycle …);
  - σ_min, μ_min, q̇_max;
  - q final planeado e medido;
  - motivo.

```bash
ros2 run lite6_challenge challenge_analyse last      # T-05: perfil de velocidade da última aproximação (CSV + PNG)
ros2 run lite6_challenge challenge_analyse campaign  # PR-03 desvio/inclinação, PR-04 velocidades, PR-05 folga → campaign.csv
ros2 run lite6_challenge challenge_analyse summary   # PR-06 ciclos, dispersão de casa, T-08 c paragens, PR-07 recuperação
```

Todos aceitam `--dir PASTA` e `--config FICHEIRO`.

## 5. Procedimentos de teste

| Teste | Procedimento | Evidência |
|---|---|---|
| T-01 | `touch k1` … `touch k4`; no robô, começar com `touch_above` 5 mm e baixar | `t01.csv`: erro < 4 mm |
| T-02 | `challenge_survey` | IK de todas as casas/lugares; 0/81 planos recusados |
| T-03 | campanha de colocações (`place` ou `game turn`), depois `challenge_analyse campaign` | PR-03 |
| T-04 | jogo completo com `game turn`, incluindo jogadas ilegais (casa ocupada, fora da vez, casa inexistente) | recusas em `moves.csv`, tabuleiro final |
| T-05 | uma colocação, depois `challenge_analyse last` | perfil, PR-04 |
| T-06 | `game turn <casa>` repetido | tempo de ciclo e q em casa (PR-06), `challenge_analyse summary` |
| T-07 | `game new … --empty …` com a reserva incompleta; marca removida antes da pega | GRASP FAILURE + RECOVERED (simulação); no robô ver nota abaixo |
| T-08 a | `goto 0.60,0 0.03` (ponto fora do alcance seguro) | REJECTED, nada enviado |
| T-08 b | `singular` | ABORT (FR-07) com μ < `mu_min`, casa |
| T-08 c | paragem a meio de um `place`; depois `home` (recusado) e `enable` | `stopped in … s`, recusa até `enable` |

A garra do Lite 6 real não dá posição dos dedos, por isso a pega vazia **não é detetada no robô** (só na simulação).
Testado no robô em 22/12/2026, sem sinal útil: o esforço das juntas (`/joint_states`, 2 jogadas com e 2 sem peça) e as
entradas da ferramenta (`get_tgpio_digital`, `get_tgpio_analog`) não distinguem a garra vazia da garra com peça.

## 6. Resultados em Gazebo (18/12/2026)

- **T-02:** 18 lugares × 3 alturas com IK; 0/81 planos P1 recusados; μ mínimo 0,106 m/rad.
- **Colocações:** erro 0,3–1,4 mm; nenhuma marca vizinha mexeu.
- **T-01 (k1):** horizontal 0,05 mm; vertical +2,8 mm, que é a folga `touch_above` mais o contacto com a barra.
- **PR-03:** descida 0,05 mm; inclinação 0,01°.
- **PR-04:** aproximação 5,8 mm/s (+15 %); trânsito 101 % de `v_peak`.
- **PR-05:** folga 28,6 mm.
- **PR-06 (`game turn`):** 32–40 s na simulação, com o Gazebo a 0,6–0,9× do tempo real.
- **T-08 b:** abortado com μ 0,0297 < 0,03 (q5 4,9°); casa em 3,6 s.
- **T-08 c:** parado dentro de uma amostra (simulação); `home` recusado até `enable`.
  No robô (22/12/2026), com a peça na garra: `stopped in 0.024 s` na subida e `stopped in 0.018 s` no transporte
  a 50 mm/s (no máximo 1,2 mm depois da última amostra em movimento). Nas duas: peça segura, movimento recusado até
  `enable`, `putdown x3` feito.
- **Pega vazia:** GRASP FAILURE; casa 6,7 s depois.

## 7. Resultados no robô (22/12/2026)

Folha de papel com casas de cerca de 56 mm (o enunciado pede 60 mm); `v_peak` 50 mm/s.

- **T-01: cumpre.** Erro nos cruzamentos k1..k4: 1,4 / 1,3 / 1,1 / 0,5 mm (limite 4 mm); r1..r3 tocados duas vezes.
- **T-03:** 20 jogadas, 17 por cima de casas ocupadas, com peças cilíndricas iguais (sem distinção X/O).
  - Colocações: 20/20 de pé, dentro da casa e sem tocar nas linhas.
  - PR-03 cumpre: desvio 0,7 mm; inclinação 0,3°.
  - PR-05 cumpre: 20/20 pegas; folga 33,9 mm (pelos ângulos; falta confirmar com régua); nenhuma vizinha deslocada
    (observação do operador).
  - **PR-01 não cumpre em todas:** 17 das 20 a menos de 5 mm do centro (15 a 17 conforme os parâmetros da câmara);
    média 2,6 mm, máximo 6,5 mm. Medido por fotografia, com a escala das linhas da grelha. As três que falham vêm de
    o1 e o3, que estavam desviados na direção em que a garra não centra a peça.
- **T-05: cumpre.** 40 aproximações: 5,6 mm/s no máximo (+12 %); pico mínimo 104 % de `v_peak`.
- **T-06: cumpre.** 11 jogadas seguidas em 3 jogos, sem falhas: ciclo 23,1 a 27,3 s, média 24,9 s (limite 30 s; alvo 12 s
  não atingido, a metade da velocidade de pico). Casa atingida no arranque e após cada jogada; dispersão máxima 0,16°
  por junta (limite 0,5°). Resultados: um empate e duas vitórias do robô.
