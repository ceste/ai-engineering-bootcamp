CALIBRATION_UNANSWERABLE = [
    {
        "id": "C01",
        "text": "Does the service offer roaming in Japan?",
        "qrels": {}
    },
    {
        "id": "C02",
        "text": "What is the monthly subscription price?",
        "qrels": {}
    },
    {
        "id": "C03",
        "text": "How many days does an approved refund take?",
        "qrels": {}
    },
    {
        "id": "C04",
        "text": "What phone number can I call for billing support?",
        "qrels": {}
    }
]


HOLDOUT_QUERIES = [
    {
        "id": "H01",
        "text": "I cannot remember my login password. Can I recover it by email?",
        "qrels": {"D02": 2, "D11": 2}
    },
    {
        "id": "H02",
        "text": "Where can I change my payment PIN?",
        "qrels": {"D03": 2}
    },
    {
        "id": "H03",
        "text": "My account is locked after too many login attempts.",
        "qrels": {"D04": 2}
    },
    {
        "id": "H04",
        "text": "Will my refund return to the same payment method?",
        "qrels": {"D07": 2}
    },
    {
        "id": "H05",
        "text": "Lampu indikator optik router saya berwarna merah. Apa artinya?",
        "qrels": {"D10": 2}
    },
    {
        "id": "H06",
        "text": "How can I measure my slow internet connection?",
        "qrels": {"D08": 2}
    },
    {
        "id": "H07",
        "text": "Pembayaran masih pending, berapa lama prosesnya?",
        "qrels": {"D06": 2}
    },
    {
        "id": "H08",
        "text": "Saya ingin mengunduh tagihan bulanan.",
        "qrels": {"D15": 2}
    },
    {
        "id": "H09",
        "text": "How many minutes until my locked account is unlocked?",
        "qrels": {}
    },
    {
        "id": "H10",
        "text": "What is the fee for replacing a broken router?",
        "qrels": {}
    },
    {
        "id": "H11",
        "text": "Which email address sends the password reset link?",
        "qrels": {}
    },
    {
        "id": "H12",
        "text": "Can I download invoices from the last 24 months?",
        "qrels": {}
    }
]