from typing import List, Tuple

Matrix = List[List[float]]
EPS = 1e-12


# (1) 행렬 입력 기능
def is_square(A: Matrix) -> bool:
    return len(A) > 0 and all(len(row) == len(A) for row in A)

def shape(A: Matrix) -> Tuple[int, int]:
    return (len(A), len(A[0]) if A else 0)

def print_matrix(A: Matrix, title: str = "") -> None:
    if title:
        print(f"\n[{title}]")
    for row in A:
        print("  " + "  ".join(f"{x:.6f}" for x in row))

def input_matrix_from_user() -> Matrix:
    print("=== 역행렬 계산 프로그램 ===")
    while True:
        try:
            n = int(input("정방행렬 크기 n을 입력하세요: ").strip())
            if n <= 0:
                print("에러: n은 1 이상의 정수여야 합니다.")
                continue
            break
        except ValueError:
            print("에러: 정수를 입력하세요.")

    A: Matrix = []
    print(f"{n}개의 행을 차례로 입력하세요. (예: 1 2 3)")
    for i in range(n):
        while True:
            try:
                tokens = input(f"{i+1}행: ").strip().split()
                if len(tokens) != n:
                    print(f"에러: 열의 개수가 {n}이 아닙니다.")
                    continue
                A.append([float(t) for t in tokens])
                break
            except ValueError:
                print("에러: 숫자만 입력하세요.")
    return A


# (2) 행렬식을 이용한 역행렬 계산 기능
def minor(A: Matrix, r: int, c: int) -> Matrix:
    return [row[:c] + row[c+1:] for i, row in enumerate(A) if i != r]

def det_recursive(A: Matrix) -> float:
    if not is_square(A):
        raise ValueError("정방행렬이 아닙니다.")
    n = len(A)
    if n == 1:
        return A[0][0]
    if n == 2:
        return A[0][0]*A[1][1] - A[0][1]*A[1][0]
    s = 0.0
    for j in range(n):
        s += ((-1)**j) * A[0][j] * det_recursive(minor(A, 0, j))
    return s

def adjugate(A: Matrix) -> Matrix:
    n = len(A)
    C = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            C[i][j] = ((-1)**(i+j)) * det_recursive(minor(A, i, j))
    return [[C[j][i] for j in range(n)] for i in range(n)]

def inverse_by_adjugate(A: Matrix) -> Matrix:
    detA = det_recursive(A)
    if abs(detA) < EPS:
        raise ZeroDivisionError("에러: 역행렬이 존재하지 않습니다 (det(A)=0).")
    Adj = adjugate(A)
    n = len(A)
    return [[Adj[i][j]/detA for j in range(n)] for i in range(n)]


# (3) 가우스-조던 소거법을 이용한 역행렬 계산 기능
def inverse_by_gauss_jordan(A: Matrix) -> Matrix:
    if not is_square(A):
        raise ValueError("정방행렬이 아닙니다.")
    n = len(A)
    aug = [A[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < EPS:
            raise ZeroDivisionError("에러: 역행렬이 존재하지 않습니다 (피벗=0).")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(2*n):
            aug[col][j] /= pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) > EPS:
                for j in range(2*n):
                    aug[r][j] -= factor * aug[col][j]

    return [row[n:] for row in aug]


# (4) 결과 출력 및 비교 기능
def matrices_almost_equal(A: Matrix, B: Matrix, tol: float = 1e-8) -> bool:
    if shape(A) != shape(B):
        return False
    n, m = shape(A)
    for i in range(n):
        for j in range(m):
            if abs(A[i][j] - B[i][j]) > tol:
                return False
    return True

def run_once_with_matrix(A: Matrix) -> None:
    if not is_square(A):
        print("에러: 정방행렬이 아닙니다.")
        return

    print_matrix(A, "입력 행렬 A")

    inv_det = None
    try:
        inv_det = inverse_by_adjugate(A)
        print_matrix(inv_det, "역행렬 (방법1: 행렬식/수반행렬)")
    except ZeroDivisionError as e:
        print("\n[방법1] 에러:", e)

    inv_gj = None
    try:
        inv_gj = inverse_by_gauss_jordan(A)
        print_matrix(inv_gj, "역행렬 (방법2: 가우스-조던)")
    except ZeroDivisionError as e:
        print("\n[방법2] 에러:", e)

    if inv_det is not None and inv_gj is not None:
        same = matrices_almost_equal(inv_det, inv_gj)
        print("\n[비교] 두 방법 결과 동일 여부:", "동일" if same else "차이 있음")
    else:
        print("\n[비교] 한 방법 이상에서 역행렬이 없어 비교 불가.")


# 메인 함수
def main():
    while True:
        A = input_matrix_from_user()
        run_once_with_matrix(A)
        again = input("\n다른 케이스를 실행할까요? (y/n): ").strip().lower()
        if again != "y":
            print("프로그램을 종료합니다.")
            break


if __name__ == "__main__":
    main()
