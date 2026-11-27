\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{rlreport}[2026/11/27 Custom Report Class for MediAlloc Project]

\LoadClass[11pt,a4paper,titlepage]{article}

\RequirePackage[utf8]{inputenc}
\RequirePackage[margin=1in]{geometry}
\RequirePackage{amsmath,amssymb,amsfonts,amsthm}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{hyperref}
\RequirePackage{cite}
\RequirePackage{listings}
\RequirePackage{xcolor}
\RequirePackage{subcaption}
\RequirePackage{microtype}
\RequirePackage{fancyhdr}

\pagestyle{fancy}
\fancyhf{}
\lhead{MediAlloc: Optimal ICU Bed Allocation via Masked RL}
\rhead{Technical Report v3.3.2}
\cfoot{\thepage}

\newcommand{\displayStyle}[1]{%
  % Command requested by professor's assignment template
}

\lstset{
  basicstyle=\ttfamily\footnotesize,
  breaklines=true,
  frame=single,
  backgroundcolor=\color{gray!10},
  keywordstyle=\color{blue},
  commentstyle=\color{green!50!black},
  stringstyle=\color{red}
}
