# gui_parts — 작업 노트

시작: 2026-12-20. 대상: kk2vrc\gui.py (대화상자에 "파츠 분해도 방식" 추가), kk2vrc\gui_parts.py (파츠 목록 편집 창, 신규),
scripts\dev_gui_parts_test.py (검사).

## 조사한 것 (바꾸지 않은 파일)

- parts_plan.json 예시 3개는 모두 CRLF 줄바꿈, 끝에 줄바꿈 없음, BOM 없음 (Path.write_text 가 Windows 에서 쓴 그대로).
  json.dumps(indent=1, ensure_ascii=False) + "\n" -> "\r\n" 으로 바꾸면 바이트까지 같다.
- 사람이 auto -> 고친 것: words(거의 전부), short, name_ko, title, 그리고 sample_c 에서 layer(5->4), check(true->false),
  sample_b 에서 파츠 추가(13). -> 편집 창에 layer(겹)와 check(확인 필요) 도 넣었다.
- parts_gen.read_plan: words 는 **모든** 파츠에 있어야 한다(build 가 false 여도, use 가 false 여도). id 중복 금지, kind 는 parts.KINDS,
  key 는 auto / grey / green / magenta / blue. layer, slug, short, name_ko, build, use, notes 는 없으면 채운다.
- parts_gen.write_plan 은 파츠의 키를 정해진 12개만 남긴다 -> side / length / colour 는 write_plan 을 거치면 사라진다 (지금은
  make_plan 이 새 목록을 만들 때만 부르므로 실제 손실은 없지만, 다른 곳에서 부르게 되면 문제).
- from_illustration: parts_plan.json 이 **이미 있으면** --out 없이 실행해도 멈추지 않고 삼면도·파츠를 그린다
  (`fresh and plan_only` 일 때만 멈춤). 그래서 창의 ① 은 목록이 있으면 물어보고 `--redo plan` 을 붙인다(옛 목록은 .old 로).
- `--redo all` / `--redo plan` 은 고친 목록을 parts_plan.json.old 로 치우고 새로 만든 뒤 멈춘다 -> ③ 에서 쓰면 확인 질문.
- 이미 그린 파츠는 words 를 고쳐도 다시 그리지 않는다(`--redo 03` 필요) -> 편집 창이 저장할 때 바뀐 번호를 알려 주고,
  대화상자가 "다시 그릴 파츠" 칸에 넣어 준다(turnaround.png 가 있을 때만).
- 화면: 이 PC 는 2560x1440, 100 %. python.exe 는 DPI 비인식이라 150 % 에서는 1280x720 짜리 화면처럼 그려지고 Windows 가 늘린다
  -> 1280x680 창과 1880x1000 창으로 찍어 본다.

## 결정

- 백업: 편집 창을 연 뒤 첫 저장 때 한 번만 parts_plan.json.bak 을 만든다(= 창을 열었을 때의 파일). 같은 창에서 여러 번 저장해도
  처음 것이 남는다.
- 새 번호: 목록에 있는 번호 + 이번에 지운 번호 + parts\NN_* 폴더 번호 중 가장 큰 것 + 1 (지운 번호를 다시 쓰면 옛 그림이 붙는다).
- 새 키(side, length, colour)는 기본값이고 원래 파일에 없었으면 쓰지 않는다. 쓸 때는 name_ko 뒤(…short, name_ko, side, length, colour, build…).
- 길이 선택지: 표는 gui_parts.LENGTHS. 처음에는 gloves / legwear / footwear 만 두었다가 parts_gen.part_keys 를 보고 넓혔다(아래 "끝난 것").

## 진행

(아래에 이어 적는다)

### 2026-12-20 — 끝난 것

- kk2vrc\gui_parts.py: `Plan`(파일만, Tk 없음), `PictureView`(원화: 휠 확대·끌기·스포이트), `Hint`(칸 이름 설명), `Editor`(창),
  `open_editor(parent, folder, on_saved)`, `main()` (`python -m kk2vrc.gui_parts <시트 폴더>`).
- kk2vrc\gui.py: `parts_redo`, `parts_command`(모듈 함수), sheet_window 안에 "파츠 분해도 방식" 틀(①②③, 입력 선택, 다시 그릴 파츠, 시드,
  결과 열기, 상태 줄), run() 안에 `parts_start`(하위 프로세스 + 기록), 메시지 큐에 ("call", 함수) 추가, 창 닫기 확인.
  시험용: state["dry_run"] (또는 환경 변수 KK2VRC_DRY_RUN=1) 이면 명령을 실행하지 않고 state["commands"] 와 기록에 남긴다.
- 작업 도중 parts_gen.py 가 바뀌었다(다른 사람 작업): part_keys / PLAN_KEYS / fit_parts. 거기에 맞춘 것:
  - 길이 선택지: gloves = 팔, legwear·footwear = 다리(part_keys 가 강제), top·dress·bodysuit = 팔(소매), accessory·frill·other = 팔+다리,
    나머지는 없음. 종류를 바꿔 길이가 맞지 않게 되면 길이를 비운다(part_keys 가 거부하므로).
  - 새 키 자리: PLAN_KEYS 와 같은 순서(name_ko 뒤 side, length, colour).
  - 저장 뒤 "다시 그릴 파츠"로 넘기는 것은 words·kind 가 바뀐 번호만(side·length·colour 는 fit_parts 가 그림을 다시 그리지 않고 적용한다고 보고 뺌),
    key(마네킹 색)가 바뀌면 turnaround.
- 화면: 이 PC 는 실제로 3840x2160 에 150 % (Tk 가 보는 화면 2560x1440). ImageGrab 은 실제 픽셀로 잡으므로 창 좌표에 1.5 를 곱해 자른다
  (scripts\dev_gui_test.py 의 기존 캡처는 이 보정이 없어 창의 왼쪽 위 2/3 만 찍힌다 — 고치지 않음, 내 파일이 아님).
- 고친 것: 칸 이름이 칸과 어긋남(프레임 Configure 가 열 폭보다 먼저 옴 -> after_idle 로 미룸), 긴 메모 때문에 원화 칸이 240 으로 줄어듦
  (필요 폭을 첫 줄 위젯으로만 계산), 창이 닫힌 뒤 남은 after 호출("invalid command name").

### 검사

- python scripts\dev_gui_parts_test.py          237 통과 / 0 실패 (--no-shots: 192, 화면에 아무것도 안 뜸)
- python scripts\dev_gui_parts_dialog.py        51 통과 / 0 실패
- python scripts\dev_gui_smoke.py               기존 버튼 4개 + 새 버튼 7개, 오류 없이 닫힘
- 그림: editor_sample_a.png, editor_sample_b.png, editor_sample_c.png (1760x1000), editor_sample_b_1280x680.png, editor_sample_b_1280x680_end.png
  (1920x1080·150 % 에 해당), editor_sample_b_1880x1000.png (1920x1080·100 %), dialog.png (805x569)

### 못 한 것 / 남은 것

- 실제 parts / parts-sheet 실행은 하지 않았다(GPU 사용 중). 명령 줄과, 두 줄짜리 python 명령으로 시작·기록·종료 처리만 확인.
- 색 고르기 창(colorchooser), 파일 찾기 창, 창 닫기 질문은 사람이 눌러 보지 않았다(스크립트가 대답).
- 진짜 150 % 화면(1920x1080)에서 본 것은 아니다. 같은 논리 크기(1280x680) 창으로 찍어 확인했다.
